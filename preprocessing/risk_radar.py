import csv
import math
from collections import defaultdict

from risk_geometry import cell, nearby_cells, project


CABLE_RULE = "radar_cable_proximity"
INFRASTRUCTURE_RULE = "critical_infrastructure_proximity"
RADAR_RULES = {
    CABLE_RULE: "No mapped cable distance for this detection",
    INFRASTRUCTURE_RULE: "No historical offshore infrastructure inventory for this detection",
}
ASSET_TYPES = {"wind": ("offshore wind structure", 2), "oil": ("oil or gas structure", 3)}
INFRASTRUCTURE_SOURCE = "Global Fishing Watch fixed infrastructure"
SEARCH_KM = max(radius for _, radius in ASSET_TYPES.values())


def infrastructure_index(directory, contacts):
    grid = defaultdict(dict)
    first, last = min(row["time_utc"][:10] for row in contacts), max(row["time_utc"][:10] for row in contacts)
    cells = {key for row in contacts for key in nearby_cells(cell(project(row["lon"], row["lat"]), SEARCH_KM))}
    if not cells:
        return grid, None
    paths = sorted(directory.glob("gfw/infrastructure/sar_fixed_infrastructure_*.csv"))
    if not paths:
        return grid, None
    with paths[-1].open(encoding="utf-8-sig", newline="") as file:
        active = set()
        for row in csv.DictReader(file):
            kind = row["label"]
            start, end, observed = row["structure_start_date"], row["structure_end_date"], row["detection_date"]
            if kind not in ASSET_TYPES or row["label_confidence"] not in ("high", "medium"):
                continue
            if not start or not observed or start > last or observed > last or (end and end < first):
                continue
            lon, lat = float(row["lon"]), float(row["lat"])
            if not (2 <= lon <= 18 and 53 <= lat <= 60):
                continue
            active.add(row["structure_id"])
            xy = project(lon, lat)
            block = cell(xy, SEARCH_KM)
            if block in cells:
                series = grid[block].setdefault(row["structure_id"], set())
                series.add((observed, start, end, kind, row["label_confidence"], xy))
    return grid, paths[-1].name if active else None


def nearby_infrastructure(grid, point, date):
    nearest = None
    highest = None
    for key in nearby_cells(cell(point, SEARCH_KM)):
        for structure, observations in grid.get(key, {}).items():
            latest = max(
                (row for row in observations if row[0] <= date and row[1] <= date and (not row[2] or date <= row[2])),
                default=None,
            )
            if latest is None:
                continue
            _, _, _, kind, label_confidence, location = latest
            asset_type, radius = ASSET_TYPES[kind]
            distance = math.dist(point, location)
            score = proximity(distance, radius)
            candidate = (score, -distance, structure, asset_type, radius, label_confidence)
            if nearest is None or -distance > nearest[1]:
                nearest = candidate
            if score > 0 and (highest is None or candidate > highest):
                highest = candidate
    return highest or nearest


def proximity(distance, radius):
    return 100 * max(0, 1 - distance / radius)


def emit_cable(row, t, events, evidence):
    distance, cable, kind = row["cable_km"], row["cable"], row["cable_kind"]
    if distance is None or distance < 0 or not cable or kind not in {"power", "telecom"}:
        return
    radius = 2 if kind == "telecom" else 1
    score = proximity(distance, radius)
    source = "GeoGuard mapped submarine cable layer"
    confidence = "medium" if kind == "power" and row["confidence"] >= .75 else "low"
    reason = "Radar contact near mapped cable" if score > 0 else "Radar contact outside the mapped cable buffer"
    events.emit(row["ship_id"], CABLE_RULE, t, t, score, confidence, reason,
                **evidence, asset_name=cable, asset_type=f"{kind} cable", distance_km=distance,
                buffer_km=radius, source=source, geometry_quality="schematic" if kind == "telecom" else "mapped")


def emit_infrastructure(row, t, events, evidence, grid, inventory):
    point = project(row["lon"], row["lat"])
    asset = nearby_infrastructure(grid, point, row["time_utc"][:10])
    score, neg_distance, structure, asset_type, radius, label_confidence = asset or (
        0, None, None, None, None, None,
    )
    confidence = "medium" if row["confidence"] >= .75 and label_confidence != "medium" else "low"
    reason = "Radar contact near mapped offshore infrastructure" if score > 0 else (
        "No historical wind or oil structure within its proximity buffer"
    )
    events.emit(row["ship_id"], INFRASTRUCTURE_RULE, t, t, score, confidence, reason,
                **evidence, asset_id=structure, asset_type=asset_type,
                distance_km=None if neg_distance is None else -neg_distance, buffer_km=radius,
                inventory=inventory, source=INFRASTRUCTURE_SOURCE, structure_confidence=label_confidence)


def score_dark_contacts(db, layers, events, timestamp):
    rows = db.execute(
        "SELECT s.ship_id, s.detection_id, s.scene_id, s.time_utc, s.is_vessel, s.confidence, "
        "s.lat, s.lon, s.length_m, s.cable, s.cable_kind, s.cable_km "
        "FROM sightings s JOIN ships v USING (ship_id) WHERE s.status = 'dark' AND v.kind = 'dark'"
    ).fetchall()
    contacts = [row for row in rows if row["is_vessel"] == 1 and row["time_utc"]
                and row["confidence"] is not None and row["lat"] is not None and row["lon"] is not None]
    grid, inventory = infrastructure_index(layers, contacts) if contacts else ({}, None)
    for row in rows:
        if not row["time_utc"]:
            continue
        t = timestamp(row["time_utc"])
        events.db.execute(
            "INSERT INTO dark_radar_contacts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (row["ship_id"], row["detection_id"], row["scene_id"], t, row["is_vessel"],
             row["confidence"], row["lat"], row["lon"], row["length_m"]),
        )
    for row in contacts:
        t = timestamp(row["time_utc"])
        evidence = {"detection_id": row["detection_id"], "scene_id": row["scene_id"],
                    "detection_confidence": row["confidence"], "assessment": "single radar position"}
        emit_cable(row, t, events, evidence)
        if inventory is not None and 2 <= row["lon"] <= 18 and 53 <= row["lat"] <= 60:
            emit_infrastructure(row, t, events, evidence, grid, inventory)
