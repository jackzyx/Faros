import argparse
import csv
import io
import json
import os
import re
import sqlite3
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, nullcontext
from datetime import datetime
from functools import lru_cache
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from zipfile import BadZipFile, ZipFile


VESSEL_CLASSES = {"class a", "class b"}
EMPTY_FIELDS = {"", "unknown", "undefined", "n/a"}
MIB = 1024 * 1024
BATCH_SIZE = 16_384
SCHEMA = """
CREATE TABLE IF NOT EXISTS ais_sources (
    id INTEGER PRIMARY KEY,
    archive TEXT NOT NULL,
    member TEXT NOT NULL,
    fingerprint TEXT NOT NULL UNIQUE,
    headers_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS report_identities (
    id INTEGER PRIMARY KEY,
    mmsi TEXT NOT NULL,
    valid_imo TEXT NOT NULL,
    UNIQUE (mmsi, valid_imo)
);
CREATE TABLE IF NOT EXISTS ais_reports (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES ais_sources(id),
    csv_record INTEGER NOT NULL,
    identity_id INTEGER REFERENCES report_identities(id),
    fields_json TEXT NOT NULL,
    field_mask TEXT
);
CREATE INDEX IF NOT EXISTS ais_reports_by_identity ON ais_reports(identity_id);
CREATE TABLE IF NOT EXISTS profile_evidence (
    source_id INTEGER NOT NULL REFERENCES ais_sources(id),
    identity_id INTEGER NOT NULL REFERENCES report_identities(id),
    reported_imo TEXT,
    name TEXT,
    callsign TEXT,
    ship_type TEXT,
    length_m REAL,
    width_m REAL,
    first_seen TEXT,
    last_seen TEXT,
    report_count INTEGER NOT NULL
);
CREATE VIEW IF NOT EXISTS resolved_identities AS
    WITH mmsi_matches AS (
        SELECT mmsi, COUNT(*) AS imo_count, MIN(valid_imo) AS only_imo
        FROM report_identities
        WHERE mmsi <> '' AND valid_imo <> ''
        GROUP BY mmsi
    ),
    resolved AS (
        SELECT i.*,
               COALESCE(NULLIF(i.valid_imo, ''), CASE WHEN m.imo_count = 1 THEN m.only_imo END) AS imo,
               COALESCE(m.imo_count, 0) AS imo_count
        FROM report_identities AS i LEFT JOIN mmsi_matches AS m USING (mmsi)
    )
    SELECT id, NULLIF(mmsi, '') AS mmsi, imo,
           COALESCE('imo:' || imo, 'mmsi:' || mmsi) AS vessel_id,
           CASE WHEN valid_imo <> '' THEN 'reported_imo'
                WHEN imo IS NOT NULL THEN 'unique_imo_for_mmsi'
                WHEN imo_count > 1 THEN 'ambiguous_mmsi'
                ELSE 'mmsi_only' END AS link_method
    FROM resolved;
CREATE VIEW IF NOT EXISTS vessel_identifiers AS
    SELECT i.vessel_id, i.imo, i.mmsi, e.reported_imo, e.name, e.callsign, e.ship_type,
           e.length_m, e.width_m, MIN(e.first_seen) AS first_seen,
           MAX(e.last_seen) AS last_seen, SUM(e.report_count) AS report_count
    FROM profile_evidence AS e JOIN resolved_identities AS i ON i.id = e.identity_id
    GROUP BY i.vessel_id, i.imo, i.mmsi, e.reported_imo, e.name,
             e.callsign, e.ship_type, e.length_m, e.width_m;
CREATE VIEW IF NOT EXISTS vessels AS
    WITH ranked AS (
        SELECT *,
               FIRST_VALUE(name) OVER (
                   PARTITION BY vessel_id ORDER BY name IS NULL, last_seen DESC, name
               ) AS latest_name,
               FIRST_VALUE(callsign) OVER (
                   PARTITION BY vessel_id ORDER BY callsign IS NULL, last_seen DESC, callsign
               ) AS latest_callsign,
               FIRST_VALUE(ship_type) OVER (
                   PARTITION BY vessel_id ORDER BY ship_type IS NULL, last_seen DESC, ship_type
               ) AS latest_ship_type
        FROM vessel_identifiers
    )
    SELECT vessel_id, imo, latest_name AS name, latest_callsign AS callsign,
           latest_ship_type AS ship_type, MIN(first_seen) AS first_seen,
           MAX(last_seen) AS last_seen, SUM(report_count) AS report_count
    FROM ranked GROUP BY vessel_id, imo, latest_name, latest_callsign, latest_ship_type;
"""
VESSEL_REPORTS_VIEW = """
CREATE VIEW IF NOT EXISTS vessel_reports AS
    SELECT i.vessel_id, i.imo, i.mmsi, COALESCE(i.link_method, 'unassigned') AS link_method,
           r.id AS report_id, s.archive, s.member, r.csv_record, s.headers_json,
           r.fields_json, r.field_mask
    FROM ais_reports AS r
    JOIN ais_sources AS s ON s.id = r.source_id
    LEFT JOIN resolved_identities AS i ON i.id = r.identity_id;
"""


def arguments():
    parser = argparse.ArgumentParser(description="Import complete Danish AIS reports and link them to vessel profiles.")
    parser.add_argument("input", type=Path, nargs="+", help="AIS ZIP files or folders of AIS ZIPs")
    parser.add_argument("--db", type=Path, required=True, help="Output SQLite database")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="CPU workers for report preparation (default: up to 4; 1 disables multiprocessing)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def archive_paths(inputs):
    paths = set()
    for source in inputs:
        if source.is_dir():
            matches = [path for path in source.glob("aisdk-*.zip") if path.is_file()]
            if not matches:
                raise ValueError(f"No aisdk-*.zip files in {source}")
            paths.update(path.resolve() for path in matches)
        elif source.is_file() and source.suffix.lower() == ".zip":
            paths.add(source.resolve())
        else:
            raise ValueError(f"Expected an AIS ZIP or directory: {source}")
    return sorted(paths)


def member_fingerprint(member):
    return f"{member.CRC:08x}:{member.file_size}"


def pending_archives(db, paths):
    seen = {fingerprint for (fingerprint,) in db.execute("SELECT fingerprint FROM ais_sources")}
    pending = []
    for path in paths:
        with ZipFile(path) as archive:
            members = [member for member in archive.infolist() if member.filename.lower().endswith(".csv")]
        if not members:
            raise ValueError(f"{path.name}: no CSV files found in the ZIP")
        new_members = []
        for member in members:
            fingerprint = member_fingerprint(member)
            if fingerprint not in seen:
                new_members.append(member)
                seen.add(fingerprint)
        if new_members:
            pending.append((path, new_members))
    return pending


def display_duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


class ImportProgress:
    def __init__(self, archives):
        self.archive_total = len(archives)
        self.total_bytes = sum(member.file_size for _, members in archives for member in members)
        self.archive_number = 0
        self.completed_bytes = 0
        self.started = monotonic()
        self.last_update = self.started
        self.interactive = sys.stdout.isatty()
        self.line_width = 0

    def update(self, member_bytes=0, *, force=False, saving=False):
        now = monotonic()
        interval = 0.5 if self.interactive else 10
        if not force and now - self.last_update < interval:
            return
        self.last_update = now

        total_read = min(self.completed_bytes + member_bytes, self.total_bytes)
        finished = self.completed_bytes == self.total_bytes and not saving
        fraction = 1.0 if finished else min(total_read / max(self.total_bytes, 1), 0.999)
        elapsed = now - self.started
        rate = total_read / elapsed if elapsed > 0 else 0
        eta = display_duration((self.total_bytes - total_read) / rate) if rate and elapsed >= 3 else "--"
        filled = int(fraction * 12)
        bar = "#" * filled + "-" * (12 - filled)
        line = f"[{bar}] {fraction:6.1%} | ZIP {self.archive_number}/{self.archive_total}"
        line += f" | {rate / MIB:.1f} MiB/s | ETA {eta}"
        if saving:
            line += " | Saving"
        if self.interactive:
            print("\r" + line.ljust(self.line_width), end="", flush=True)
            self.line_width = len(line)
        else:
            print(line, flush=True)

    def clear(self):
        if self.line_width:
            print("\r" + " " * self.line_width + "\r", end="", flush=True)
            self.line_width = 0

    def log(self, message):
        self.clear()
        print(message, flush=True)

    def close(self):
        if self.line_width:
            print(flush=True)
            self.line_width = 0


def clean(value):
    value = value.strip().encode("utf-8", errors="replace").decode("utf-8")
    return value if value.lower() not in EMPTY_FIELDS else None


def pack_fields(row):
    mask = 0
    values = []
    for index, value in enumerate(row):
        if value and value.strip().lower() not in EMPTY_FIELDS:
            mask |= 1 << index
            values.append(value)
    return json.dumps(values, ensure_ascii=True, separators=(",", ":")), format(mask, "x")


def dimension(value):
    try:
        metres = float(value.strip().replace(",", "."))
    except ValueError:
        return None
    return metres if 0 < metres < float("inf") else None


@lru_cache(maxsize=8192)
def valid_imo(value):
    digits = value.upper().removeprefix("IMO").strip()
    if not re.fullmatch(r"[1-9][0-9]{6}", digits):
        return ""
    checksum = sum(int(digit) * weight for digit, weight in zip(digits[:6], range(7, 1, -1)))
    return digits if checksum % 10 == int(digits[-1]) else ""


@lru_cache(maxsize=4096)
def normalized_timestamp(value):
    try:
        return datetime.strptime(value.strip(), "%d/%m/%Y %H:%M:%S").isoformat()
    except ValueError:
        return None


@lru_cache(maxsize=8192)
def report_identity(mobile, mmsi, imo):
    mobile = mobile.strip().lower()
    if mobile and mobile not in VESSEL_CLASSES:
        return None
    imo = valid_imo(imo)
    mmsi = mmsi.strip()
    if not re.fullmatch(r"[0-9]{9}", mmsi) or mmsi == "000000000":
        mmsi = ""
    if (mobile in VESSEL_CLASSES and mmsi) or imo:
        return mmsi, imo
    return None


def identity_id(db, identities, pair):
    if pair not in identities:
        db.execute("INSERT OR IGNORE INTO report_identities (mmsi, valid_imo) VALUES (?, ?)", pair)
        identities[pair] = db.execute(
            "SELECT id FROM report_identities WHERE mmsi = ? AND valid_imo = ?", pair
        ).fetchone()[0]
    return identities[pair]


def report_column_indices(headers):
    columns = (
        "type of mobile", "mmsi", "imo", "timestamp", "name", "callsign",
        "ship type", "length", "width",
    )
    header_indices = {name.lstrip("#").strip().lower(): index for index, name in enumerate(headers)}
    return [header_indices.get(column) for column in columns]


def prepare_batch(rows, indices):
    reports = []
    summaries = {}
    for row in rows:
        mobile, mmsi, imo, timestamp, name, call, ship_type, length, width = (
            row[index] if index is not None and index < len(row) else "" for index in indices
        )
        pair = report_identity(mobile, mmsi, imo)
        if pair:
            observed_at = normalized_timestamp(timestamp)
            key = (pair, imo, name, call, ship_type, length, width)
            summary = summaries.get(key)
            if summary is None:
                summaries[key] = [observed_at, observed_at, 1]
            else:
                if observed_at is not None:
                    if summary[0] is None or observed_at < summary[0]:
                        summary[0] = observed_at
                    if summary[1] is None or observed_at > summary[1]:
                        summary[1] = observed_at
                summary[2] += 1
        fields_json, field_mask = pack_fields(row)
        reports.append((pair, fields_json, field_mask))
    return reports, summaries


def prepared_batches(rows, indices, compressed, pool, workers):
    if pool is None:
        while batch := list(islice(rows, BATCH_SIZE)):
            yield prepare_batch(batch, indices), compressed.tell()
        return

    pending = deque()
    try:
        while len(pending) < workers + 1 and (batch := list(islice(rows, BATCH_SIZE))):
            pending.append((pool.submit(prepare_batch, batch, indices), compressed.tell()))
        while pending:
            future, offset = pending.popleft()
            yield future.result(), offset
            if batch := list(islice(rows, BATCH_SIZE)):
                pending.append((pool.submit(prepare_batch, batch, indices), compressed.tell()))
    finally:
        for future, _ in pending:
            future.cancel()


def write_reports(db, source_id, headers, rows, compressed, progress, pool, workers):
    summaries = {}
    identities = {}
    record = 2
    indices = report_column_indices(headers)
    with closing(prepared_batches(rows, indices, compressed, pool, workers)) as batches:
        for (reports, batch_summaries), offset in batches:
            for (pair, *metadata), (first_seen, last_seen, count) in batch_summaries.items():
                linked_id = identity_id(db, identities, pair)
                key = (linked_id, *metadata)
                summary = summaries.get(key)
                if summary is None:
                    summaries[key] = [first_seen, last_seen, count]
                else:
                    if first_seen is not None and (summary[0] is None or first_seen < summary[0]):
                        summary[0] = first_seen
                    if last_seen is not None and (summary[1] is None or last_seen > summary[1]):
                        summary[1] = last_seen
                    summary[2] += count
            db.executemany(
                """INSERT INTO ais_reports (source_id, csv_record, identity_id, fields_json, field_mask)
                   VALUES (?, ?, ?, ?, ?)""",
                ((source_id, number, identities.get(pair), fields_json, field_mask)
                 for number, (pair, fields_json, field_mask) in enumerate(reports, start=record)),
            )
            record += len(reports)
            progress.update(offset)
    return record - 2, summaries


def evidence_rows(source_id, summaries):
    for (linked_id, imo, name, call, ship_type, length, width), counts in summaries.items():
        yield (
            source_id, linked_id, clean(imo), clean(name), clean(call), clean(ship_type),
            dimension(length), dimension(width), *counts,
        )


def import_member(db, path, archive, member, progress, pool, workers):
    fingerprint = member_fingerprint(member)
    if db.execute("SELECT 1 FROM ais_sources WHERE fingerprint = ?", (fingerprint,)).fetchone():
        progress.log(f"{path.name} / {member.filename}: already imported")
        return 0

    progress.log(f"Importing {path.name} / {member.filename}...")
    with archive.open(member) as compressed, io.TextIOWrapper(
        compressed, encoding="utf-8-sig", errors="surrogateescape", newline=""
    ) as source:
        rows = csv.reader(source, strict=True)
        headers = next(rows, None)
        if not headers:
            raise ValueError(f"{path.name} / {member.filename}: missing CSV header")
        result = db.execute(
            "INSERT INTO ais_sources (archive, member, fingerprint, headers_json) VALUES (?, ?, ?, ?)",
            (path.name, member.filename, fingerprint, json.dumps(headers)),
        )
        source_id = result.lastrowid
        report_count, summaries = write_reports(
            db, source_id, headers, rows, compressed, progress, pool, workers
        )
    db.executemany(
        """INSERT INTO profile_evidence (
               source_id, identity_id, reported_imo, name, callsign, ship_type,
               length_m, width_m, first_seen, last_seen, report_count
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        evidence_rows(source_id, summaries),
    )
    return report_count


def import_archive(db, path, members, progress, pool, workers):
    with ZipFile(path) as archive:
        report_count = 0
        with db:
            db.execute("BEGIN IMMEDIATE")
            for member in members:
                report_count += import_member(db, path, archive, member, progress, pool, workers)
                progress.completed_bytes += member.file_size
            progress.update(force=True, saving=True)
        progress.log(f"{path.name}: saved {report_count:,} reports")


def prepare_database(db):
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE name IN ('profile_imports', 'imports')"
    ).fetchone():
        raise ValueError("Use a new --db path for the full AIS import.")
    db.executescript(SCHEMA)
    with db:
        db.execute("BEGIN IMMEDIATE")
        columns = {column[1] for column in db.execute("PRAGMA table_info(ais_reports)")}
        if "field_mask" not in columns:
            db.execute("ALTER TABLE ais_reports ADD COLUMN field_mask TEXT")
            db.execute("DROP VIEW IF EXISTS vessel_reports")
        db.execute(VESSEL_REPORTS_VIEW)


def process(args):
    paths = archive_paths(args.input)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.db)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA cache_size = -131072")
        prepare_database(db)
        pending = pending_archives(db, paths)
        skipped = len(paths) - len(pending)
        if skipped:
            print(f"Skipping {skipped:,} ZIP(s) with no new CSV files.", flush=True)
        if pending:
            progress = ImportProgress(pending)
            progress.log(
                f"Importing {len(pending):,} ZIP(s), "
                f"{progress.total_bytes / 1e9:.1f} GB of uncompressed CSV data, "
                f"with {args.workers} CPU worker(s)."
            )
            try:
                pool_context = (
                    ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"))
                    if args.workers > 1 else nullcontext()
                )
                with pool_context as pool:
                    for number, (path, members) in enumerate(pending, start=1):
                        progress.archive_number = number
                        import_archive(db, path, members, progress, pool, args.workers)
                progress.update(force=True)
            finally:
                progress.close()
        vessel_count = db.execute("SELECT COUNT(*) FROM vessels").fetchone()[0]
        print(f"Vessel profiles: {vessel_count:,}")
    print(f"Database: {args.db.resolve()}")


if __name__ == "__main__":
    try:
        process(arguments())
    except (ValueError, OSError, BadZipFile, BrokenProcessPool, csv.Error, sqlite3.Error) as error:
        print(f"AIS import failed: {error}", file=sys.stderr)
        sys.exit(1)
