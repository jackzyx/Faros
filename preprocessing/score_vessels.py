import argparse
import csv
import json
import math
import os
import sqlite3
import tempfile
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from risk_geometry import Geography, cell, get_scenes, inside, nearby_cells, project
from risk_history import score_history
from risk_radar import RADAR_RULES, score_dark_contacts


RULES = {
    "cable_proximity": "No continuously observed activity in a mapped cable corridor",
    "low_speed": "No qualifying movement window with enough comparable traffic",
    "ship_to_ship": "No adequately observed offshore encounter assessment",
    "route_deviation": "Too few previous trips on the same directed itinerary",
    "unusual_region": "Insufficient prior vessel and peer coverage for regional novelty",
    "satellite_position": "No unambiguous Sentinel-1 detection with a reliable AIS position",
    "implausible_manoeuvres": "No reliable manoeuvre measurements with enough comparable traffic",
}
MAX_GAP = 360
WINDOW = 1800
DAY = 86400
FISHING = {"engaged in fishing", "7"}
ANCHORED = {"at anchor", "moored", "aground", "1", "5", "6"}
TRANSIT = {"under way using engine", "under way sailing", "constrained by her draught", "0", "4", "8"}
SERVICE_TYPES = {"tug", "pilot", "port tender", "towing", "towing long/wide"}
KNOTS_PER_KM_SECOND = 3600 / 1.852


@dataclass(slots=True)
class Position:
    time: float
    x: float
    y: float
    speed: float | None
    status: str

    @property
    def xy(self):
        return self.x, self.y


def timestamp(value):
    date = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return date.timestamp()


def iso(time):
    return datetime.fromtimestamp(time, timezone.utc).isoformat(timespec="milliseconds")


def ramp(value, low, high):
    return max(0, min(1, (value - low) / (high - low)))


def percentile(values, quantile):
    index = (len(values) - 1) * quantile
    low = int(index)
    return values[low] + (values[math.ceil(index)] - values[low]) * (index - low)


def speed_between(a, b):
    return math.dist(a.xy, b.xy) * KNOTS_PER_KM_SECOND / (b.time - a.time)


def reliable(a, b):
    return 0 < b.time - a.time <= MAX_GAP and speed_between(a, b) <= 70


def track_segments(track):
    start = 0
    for index in range(1, len(track)):
        if not reliable(track[index - 1], track[index]):
            yield track[start:index]
            start = index
    if track:
        yield track[start:]


def phase(position, geo):
    if position.status in FISHING:
        return "fishing"
    if position.status in ANCHORED:
        return "anchored_or_moored"
    if geo.has_ports:
        return "port_approach" if geo.port(position.xy) is not None else "open_water"
    return "unknown"


def windows(track, geo):
    for segment in track_segments(track):
        start = 0
        previous = phase(segment[0], geo)
        for index, point in enumerate(segment[1:], 1):
            current = phase(point, geo)
            if current != previous:
                yield previous, segment[start:index]
                start = index
            elif point.time - segment[start].time >= WINDOW:
                yield previous, segment[start:index + int(point.time - segment[start].time == WINDOW)]
                start = index
            previous = current
        yield previous, segment[start:]


def interpolation(track, time):
    index = bisect_left(track, time, key=lambda point: point.time)
    if index < len(track) and track[index].time == time:
        point = track[index]
        if (0 < index < len(track) - 1 and not reliable(track[index - 1], point)
                and not reliable(point, track[index + 1])
                and reliable(track[index - 1], track[index + 1])):
            return None
        return point.xy, point.speed, 0, 0
    if index == 0 or index == len(track):
        return None
    a, b = track[index - 1:index + 1]
    if not reliable(a, b):
        return None
    gap = b.time - a.time
    fraction = (time - a.time) / gap
    xy = a.x + fraction * (b.x - a.x), a.y + fraction * (b.y - a.y)
    speed = None if a.speed is None or b.speed is None else a.speed + fraction * (b.speed - a.speed)
    return xy, speed, gap, min(time - a.time, b.time - time)


def get_inputs(db):
    ships = {row["ship_id"]: dict(row) for row in db.execute(
        "SELECT ship_id, mmsi, name, ship_type, length, kind FROM ships"
    )}
    tracks = defaultdict(list)
    for ship, time, lat, lon, speed, status in db.execute(
        "SELECT ship_id, time, lat, lon, sog, nav_status FROM positions ORDER BY ship_id, time"
    ):
        if ship not in ships or ships[ship]["kind"] != "ais":
            continue
        if time is None or lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        at = timestamp(time)
        if tracks[ship] and at <= tracks[ship][-1].time:
            continue
        x, y = project(lon, lat)
        speed = speed if speed is not None and 0 <= speed < 102.2 else None
        tracks[ship].append(Position(at, x, y, speed, (status or "").lower()))
    return ships, tracks


def clean_tracks(tracks, db):
    flags = []
    for ship, track in tracks.items():
        remove = set()
        for index, (a, b, c) in enumerate(zip(track, track[1:], track[2:]), 1):
            if not reliable(a, c):
                continue
            ab, bc, ac = math.dist(a.xy, b.xy), math.dist(b.xy, c.xy), math.dist(a.xy, c.xy)
            reference = max((p.speed for p in (a, b, c) if p.speed is not None), default=0)
            if (min(ab, bc) >= .15 and ac < min(ab, bc) / 2
                    and min(speed_between(a, b), speed_between(b, c)) > reference + 8):
                remove.add(index)
                flags.append((ship, b.time, b.time, "isolated_position_jump", 1))
        if remove:
            tracks[ship] = [point for index, point in enumerate(track) if index not in remove]
    db.executemany("INSERT INTO track_quality_flags VALUES (?, ?, ?, ?, ?)", flags)


class Events:
    def __init__(self, db):
        self.db = db
        self.rows = []

    def emit(self, ship, rule, start, end, score, confidence, reason, **evidence):
        self.rows.append((ship, rule, start, end, round(score, 3), confidence, reason,
                          json.dumps(evidence, separators=(",", ":"), allow_nan=False)))
        if len(self.rows) >= 5000:
            self.flush()

    def flush(self):
        self.db.executemany(
            "INSERT INTO risk_events(ship_id, rule, start_time, end_time, score, confidence, reason, evidence)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", self.rows
        )
        self.rows.clear()


def dimensions(ship):
    length = ship["length"]
    kind = (ship["ship_type"] or "").strip().lower()
    if not kind or kind in {"other", "reserved"} or length is None or not 2 <= length <= 500:
        return None
    return kind, math.floor(math.log(length, 1.7))


def manoeuvres(points, length):
    turns = []
    radii = []
    speeds = []
    for a, b, c in zip(points, points[1:], points[2:]):
        ab, bc, ac = math.dist(a.xy, b.xy), math.dist(b.xy, c.xy), math.dist(a.xy, c.xy)
        measured = [p.speed for p in (a, b, c) if p.speed is not None]
        if not measured:
            continue
        first, second = speed_between(a, b), speed_between(b, c)
        if min(first, second) > max(measured) + 8 and ac < max(ab, bc) / 2:
            continue
        speeds.append(min(first, second))
        if min(ab, bc) < 0.04 or min(first, second) < 2:
            continue
        ux, uy, vx, vy = b.x - a.x, b.y - a.y, c.x - b.x, c.y - b.y
        cross = abs(ux * vy - uy * vx)
        turn = math.degrees(math.atan2(cross, ux * vx + uy * vy))
        if turn >= 5 and cross > 0:
            turns.append(turn * 120 / (c.time - a.time))
            radii.append(ab * bc * ac * 500 / cross / length)
    return (
        max(turns, default=None),
        min(radii, default=None),
        max(speeds, default=None),
    )


def fishing_like(ship, end, speed, indirectness, prior_fishing):
    return any(
        prior_end < end and abs(speed - prior_speed) <= 1.0
        and abs(indirectness - prior_indirectness) <= 0.15
        for prior_end, prior_speed, prior_indirectness in prior_fishing[ship]
    )


def movement(tracks, ships, geo, events):
    records = []
    for ship, track in tracks.items():
        group = dimensions(ships[ship])
        for context, points in windows(track, geo):
            if len(points) < 5 or points[-1].time - points[0].time < 1440:
                continue
            speeds = [p.speed for p in points if p.speed is not None]
            if len(speeds) < len(points) * 0.75:
                continue
            mid = points[len(points) // 2].xy
            direct = math.dist(points[0].xy, points[-1].xy)
            distance = sum(math.dist(a.xy, b.xy) for a, b in zip(points, points[1:]))
            indirectness = max(0, 1 - direct / distance) if distance >= 0.15 else None
            speed = median(speeds)
            measures = manoeuvres(points, ships[ship]["length"]) if group is not None else None
            records.append((points[-1].time, points[0].time, ship, context, cell(mid, 50),
                            speed, indirectness, direct, distance, points[0].status,
                            all(p.status in {"", "unknown", "unknown value", "15"} for p in points),
                            sum(p.status in TRANSIT for p in points) >= len(points) * 0.75,
                            measures))
    speed_history = defaultdict(list)
    turn_history = defaultdict(list)
    prior_fishing = defaultdict(list)
    cached_groups = {}
    for end, start, ship, context, area, speed, indirectness, direct, distance, status, unknown, transit, measures in sorted(records):
        group = dimensions(ships[ship])
        kind = (ships[ship]["ship_type"] or "").strip().lower()
        reason = None
        if context == "fishing":
            reason = "Fishing activity"
            if indirectness is not None:
                prior_fishing[ship].append((end, speed, indirectness))
        elif kind == "fishing" and unknown and indirectness is not None and fishing_like(
            ship, start, speed, indirectness, prior_fishing
        ):
            reason = "Likely fishing"
        if reason is not None:
            events.emit(ship, "low_speed", start, end, 0, "high" if reason == "Fishing activity" else "medium",
                        reason, median_sog_kn=speed, distance_km=distance, displacement_km=direct)
        elif group and context != "unknown" and (kind != "fishing" or transit or status in ANCHORED):
            key = group, context, area
            peers = baseline(speed_history[key], cached_groups, ("speed", key), start, ship)
            if peers:
                speeds, indirectnesses = peers
                p01, p10 = percentile(speeds, .01), percentile(speeds, .10)
                slow = 1 - ramp(speed, p01, p10) if p10 > p01 else float(speed < p10)
                indirect = upper_tail(indirectness, indirectnesses)
                events.emit(
                    ship, "low_speed", start, end, 100 * (.65 * slow + .35 * indirect), "medium",
                    "Movement compared with earlier local peers", median_sog_kn=speed,
                    distance_km=distance, displacement_km=direct, indirectness=indirectness,
                    context=context, area=area, ship_type=kind, length_band=group[1],
                    peer_windows=len(speeds), speed_p01=p01, speed_p10=p10,
                    slow_component=slow, indirectness_component=indirect,
                )
            speed_history[key].append((end, ship, speed, indirectness))
        if measures is None or context == "unknown":
            continue
        turn, radius, implied = measures
        key = group, context, int(speed / 4)
        peers = baseline(turn_history[key], cached_groups, ("turn", key), start, ship)
        measurements = (None if radius is None else -radius, implied)
        if peers:
            components = [100 * upper_tail(value, sample, minimum=30, extreme=.995)
                          if value is not None and len(sample) >= 30 else None
                          for value, sample in zip(measurements, peers)]
            if any(value is not None for value in components):
                events.emit(
                    ship, "implausible_manoeuvres", start, end,
                    max(value for value in components if value is not None), "medium",
                    "Track geometry compared with earlier vessel manoeuvres",
                    track_turn_deg_min=turn, radius_ship_lengths=radius, implied_speed_kn=implied,
                    median_sog_kn=speed, component_scores=dict(zip(("radius", "speed"), components)),
                    context=context, peer_windows=[len(sample) for sample in peers],
                    turn_source="changes in position-derived bearing",
                )
        turn_history[key].append((end, ship, *measurements))


def baseline(history, cache, key, start, ship):
    cut = int(start // DAY) * DAY
    cache_key = key, cut, ship
    if cache_key in cache:
        return cache[cache_key]
    prior = [row for row in history if row[0] < cut and row[1] != ship]
    result = None
    if len(prior) >= 40 and len({row[1] for row in prior}) >= 5:
        result = [sorted(value for value in column if value is not None)
                  for column in zip(*(row[2:] for row in prior))]
    cache[cache_key] = result
    return result


def upper_tail(value, sample, minimum=30, extreme=.99):
    if value is None or len(sample) < minimum:
        return 0
    low, high = percentile(sample, .90), percentile(sample, extreme)
    return ramp(value, low, high) if high > low else float(value > high)


def cables(tracks, geo, events):
    if not geo.cables.buckets:
        return
    for ship, track in tracks.items():
        departures = {}
        prior_speeds = defaultdict(lambda: ([], []))
        for points in track_segments(track):
            active = defaultdict(list)
            for point in points:
                distances = geo.cables.distances(point.xy)
                for route in tuple(active):
                    if distances.get(route, math.inf) > route[2]:
                        observations = active.pop(route)
                        if cable_event(ship, route, observations, departures, prior_speeds, events):
                            departures[route] = point.time
                for route, distance in distances.items():
                    if distance <= route[2]:
                        active[route].append((point, distance))
                if not distances and point.speed is not None and point.status in TRANSIT:
                    times, speeds = prior_speeds[cell(point.xy, 30)]
                    times.append(point.time)
                    speeds.append(point.speed)
            for route, observations in active.items():
                cable_event(ship, route, observations, departures, prior_speeds, events)


def cable_event(ship, route, observations, departures, prior_speeds, events):
    first, last = observations[0][0], observations[-1][0]
    if len(observations) < 3 or last.time - first.time < 180:
        return False
    name, source, radius = route
    distance = median([distance for _, distance in observations])
    dwell = (last.time - first.time) / 60
    observed_speeds = [point.speed for point, _ in observations if point.speed is not None]
    if len(observed_speeds) < len(observations) * .75:
        return False
    speed = median(observed_speeds)
    times, speeds = prior_speeds[cell(first.xy, 30)]
    baseline_speeds = speeds[bisect_left(times, first.time - DAY):bisect_left(times, first.time)]
    baseline = median(baseline_speeds) if len(baseline_speeds) >= 10 else None
    slowing = ramp(1 - speed / baseline, .25, .75) if baseline is not None and baseline >= 3 else 0
    repeated = .7 if 0 < first.time - departures.get(route, -math.inf) <= DAY else 0
    anchoring = max(
        sum(point.status in {"at anchor", "1"} for point, _ in observations) / len(observations),
        .5 * sum(point.status in FISHING and point.speed is not None and 1 <= point.speed <= 5
                 for point, _ in observations) / len(observations),
    )
    signals = {"Unexpected slowing": slowing, "Repeated passes": repeated,
               "Anchoring or fishing-speed activity": anchoring}
    reason = max(signals, key=signals.get)
    activity = signals[reason]
    score = 100 * (1 - distance / radius) * ramp(dwell, 3, 45) * activity
    events.emit(
        ship, "cable_proximity", first.time, last.time, score,
        "low" if radius == 2 else "medium", reason if activity else "Observed cable crossing",
        cable=name, source=source, median_cable_distance_km=distance, corridor_km=radius,
        dwell_minutes=dwell, median_sog_kn=speed, earlier_local_transit_sog_kn=baseline,
        activity_signals=signals,
    )
    return True


ENCOUNTER_STEP = 120
ENCOUNTER_RANGE = .5


def encounters(tracks, ships, geo, events):
    if not geo.has_shore or not geo.has_ports:
        return
    frames = defaultdict(list)
    for ship, track in tracks.items():
        kind = (ships[ship]["ship_type"] or "").strip().lower()
        for points in track_segments(track):
            if points[-1].time - points[0].time < ENCOUNTER_STEP:
                continue
            for a, b in zip(points, points[1:]):
                if a.speed is None or b.speed is None:
                    continue
                if kind in SERVICE_TYPES and (a.status in ANCHORED or b.status in ANCHORED):
                    continue
                for t in range(math.ceil(a.time / ENCOUNTER_STEP) * ENCOUNTER_STEP,
                               math.ceil(b.time), ENCOUNTER_STEP):
                    fraction = (t - a.time) / (b.time - a.time)
                    xy = a.x + fraction * (b.x - a.x), a.y + fraction * (b.y - a.y)
                    if geo.offshore(xy) and geo.port(xy) is None:
                        speed = a.speed + fraction * (b.speed - a.speed)
                        frames[t].append((ship, xy, speed))
    active = {}
    clear = {}
    for t, frame in sorted(frames.items()):
        pairs = set()
        grid = defaultdict(list)
        for ship, xy, speed in frame:
            key = cell(xy, ENCOUNTER_RANGE)
            for other, position, other_speed in (
                entry for key2 in nearby_cells(key) for entry in grid.get(key2, ())
            ):
                separation = math.dist(xy, position)
                if ship == other or separation > ENCOUNTER_RANGE:
                    continue
                pair = tuple(sorted((ship, other)))
                pairs.add(pair)
                order = (speed, other_speed) if pair[0] == ship else (other_speed, speed)
                observations = active.get(pair)
                if observations and t - observations[-1][0] != ENCOUNTER_STEP:
                    encounter_event(pair, observations, events)
                    observations = None
                if observations is None:
                    observations = active[pair] = []
                observations.append((t, separation, *order))
            grid[key].append((ship, xy, speed))
        nearby_ships = {ship for pair in pairs for ship in pair}
        for ship, _, _ in frame:
            if ship in nearby_ships:
                clear.pop(ship, None)
                continue
            start, previous = clear.get(ship, (t, t))
            if t - previous != ENCOUNTER_STEP:
                start = t
            if t - start >= WINDOW:
                events.emit(ship, "ship_to_ship", start, t, 0, "medium",
                            "No vessel within 500 m in observed offshore AIS traffic",
                            search_radius_m=500, minutes_observed=(t - start) / 60)
                start = t
            clear[ship] = start, t
        for pair in active.keys() - pairs:
            encounter_event(pair, active.pop(pair), events)
    for pair, observations in active.items():
        encounter_event(pair, observations, events)


def encounter_event(pair, observations, events):
    start, end = observations[0][0], observations[-1][0]
    duration = (end - start) / 60
    if duration < 20:
        return
    separation = median([row[1] for row in observations])
    speeds = [median(column) for column in zip(*(row[2:] for row in observations))]
    low_speed = 1 - ramp(max(speeds), 2, 5)
    score = 100 * (.50 * ramp(duration, 20, 120) + .30 * (1 - separation / .5) + .20 * low_speed)
    for index, ship in enumerate(pair):
        events.emit(ship, "ship_to_ship", start, end, score, "medium",
                    "Sustained offshore AIS encounter", other_ship_id=pair[1 - index],
                    median_separation_m=separation * 1000, median_sog_kn=speeds[index],
                    other_median_sog_kn=speeds[1 - index], minutes_observed=duration,
                    offshore_proxy="at least 10 km from mapped shoreline",
                    stronger_event_reference=duration >= 120 and max(speeds) < 2)


def satellite(db, tracks, ships, scenes, events):
    best = {}
    for row in db.execute(
        "SELECT ship_id, detection_id, scene_id, time_utc, lat, lon, length_m, confidence "
        "FROM sightings WHERE status = 'matched' AND is_vessel = 1"
    ):
        ship, detection, scene_id, time, lat, lon, length, detection_confidence = row
        if (scene_id not in scenes or ship not in tracks or length is None or length <= 0
                or detection_confidence is None or detection_confidence < .75):
            continue
        ring, radar_uncertainty, begin, finish, corrections = scenes[scene_id]
        t = timestamp(time)
        radar = project(lon, lat)
        begin, finish = timestamp(begin), timestamp(finish)
        if not begin <= t <= finish or not inside(radar, ring):
            continue
        candidates = []
        for other, track in tracks.items():
            ais_length = ships[other]["length"]
            if t < track[0].time or t > track[-1].time:
                continue
            estimate = interpolation(track, t)
            if estimate is None:
                continue
            xy, speed, gap, nearest = estimate
            raw_separation = math.dist(xy, radar) * 1000
            if raw_separation > 2500:
                continue
            mmsi = ships[other]["mmsi"]
            correction = corrections.get(str(int(mmsi))) if mmsi is not None else None
            projected = xy
            shift = 0
            if correction is not None:
                reference, offset, age = correction
                disagreement = math.dist(reference, xy) * 1000
                timing_budget = (speed or 0) * .51444 * (finish - begin)
                if age <= 180 and disagreement <= 150 + timing_budget:
                    projected = xy[0] + offset[0], xy[1] + offset[1]
                    shift = math.hypot(*offset) * 1000
                else:
                    correction = None
            separation = math.dist(projected, radar) * 1000
            credible = (correction is not None or (speed is not None and speed <= 1)) and nearest <= 180
            if separation > 1000:
                continue
            if ais_length is None or ais_length <= 0:
                if separation <= 500:
                    candidates.append((other, separation, math.inf, gap, nearest, xy, False, shift))
                continue
            error = abs(ais_length - length) / max(ais_length, length)
            if error <= .35:
                candidates.append((other, separation, error, gap, nearest, xy, credible, shift))
        if len(candidates) != 1 or candidates[0][0] != ship:
            continue
        _, separation, length_error, gap, nearest, xy, credible, shift = candidates[0]
        if not credible or not inside(xy, ring):
            continue
        interpolation_uncertainty = nearest * 0.75
        uncertainty = math.hypot(radar_uncertainty, 20, interpolation_uncertainty, .2 * shift)
        z = separation / uncertainty
        match = (length_error, gap, t)
        key = ship, scene_id
        if key not in best or match < best[key][0]:
            best[key] = (match, detection, separation, uncertainty, z, detection_confidence, length, shift)
    for (ship, scene), (match, detection, separation, uncertainty, z, confidence, length, shift) in best.items():
        length_error, gap, t = match
        events.emit(ship, "satellite_position", t, t, 100 * ramp(z, 2, 5),
                    "medium", "Unique length-compatible Sentinel-1 detection and AIS track",
                    scene_id=scene, detection_id=detection, separation_m=separation,
                    combined_uncertainty_m=uncertainty, uncertainty_model="provisional",
                    z=z, ais_bracket_seconds=gap, detection_confidence=confidence,
                    radar_length_m=length, relative_length_difference=length_error,
                    scene_doppler_correction_m=shift)


SCHEMA = """
CREATE TABLE ships (
    ship_id TEXT PRIMARY KEY, mmsi INTEGER, name TEXT, ship_type TEXT, kind TEXT NOT NULL
);
CREATE TABLE rules (rule TEXT PRIMARY KEY, unavailable_reason TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE replay (
    replay_time REAL NOT NULL, first_ais_time REAL NOT NULL, last_ais_time REAL NOT NULL
);
CREATE TABLE risk_events (
    event_id INTEGER PRIMARY KEY, ship_id TEXT NOT NULL REFERENCES ships,
    rule TEXT NOT NULL REFERENCES rules, start_time REAL NOT NULL,
    end_time REAL NOT NULL CHECK (end_time >= start_time),
    score REAL NOT NULL CHECK (score BETWEEN 0 AND 100),
    confidence TEXT NOT NULL, reason TEXT NOT NULL, evidence TEXT NOT NULL
);
CREATE TABLE track_quality_flags (
    ship_id TEXT NOT NULL REFERENCES ships, start_time REAL NOT NULL,
    end_time REAL NOT NULL, flag TEXT NOT NULL, occurrences INTEGER NOT NULL
);
CREATE TABLE dark_radar_contacts (
    ship_id TEXT NOT NULL REFERENCES ships, detection_id TEXT NOT NULL,
    scene_id TEXT, detection_time REAL NOT NULL, is_vessel INTEGER,
    detection_confidence REAL, lat REAL, lon REAL, length_m REAL,
    PRIMARY KEY (ship_id, detection_id)
);
"""

SUMMARY = """
WITH ranked AS (
    SELECT e.*, ROW_NUMBER() OVER (
        PARTITION BY e.ship_id, e.rule ORDER BY e.score DESC, e.end_time DESC, e.event_id
    ) AS rank
    FROM risk_events AS e CROSS JOIN replay AS p
    WHERE e.end_time > p.replay_time - 86400 AND e.end_time <= p.replay_time
), observed AS (
    SELECT DISTINCT ship_id FROM vessel_coverage CROSS JOIN replay
    WHERE last_time > replay_time - 86400 AND first_time <= replay_time
)
SELECT s.ship_id, s.mmsi, s.name, s.ship_type, s.kind, r.rule, e.score,
       CASE WHEN e.score IS NULL THEN 'Unavailable' ELSE 'Scored' END AS status,
       e.confidence,
       strftime('%Y-%m-%dT%H:%M:%fZ', e.start_time, 'unixepoch') AS event_start_utc,
       strftime('%Y-%m-%dT%H:%M:%fZ', e.end_time, 'unixepoch') AS event_end_utc,
       e.end_time - e.start_time AS duration_seconds,
       COALESCE(e.reason, CASE WHEN r.rule IN ('radar_cable_proximity', 'critical_infrastructure_proximity') THEN
                                 CASE WHEN radar.ship_id IS NULL THEN 'No dark radar contact in the replay window'
                                      WHEN radar.is_vessel IS NOT 1 THEN 'Radar classifier did not label the contact as a vessel'
                                      ELSE r.unavailable_reason END
                              WHEN s.kind <> 'ais' THEN 'Radar observation has no confirmed AIS identity'
                              WHEN observed.ship_id IS NULL THEN 'No AIS position in the replay window'
                              ELSE r.unavailable_reason END) AS reason,
       e.evidence,
       strftime('%Y-%m-%dT%H:%M:%fZ', p.replay_time, 'unixepoch') AS replay_time_utc
FROM ships AS s CROSS JOIN rules AS r CROSS JOIN replay AS p
LEFT JOIN ranked AS e ON e.ship_id = s.ship_id AND e.rule = r.rule AND e.rank = 1
LEFT JOIN observed ON observed.ship_id = s.ship_id
LEFT JOIN (
    SELECT ship_id, max(is_vessel) AS is_vessel
    FROM dark_radar_contacts CROSS JOIN replay
    WHERE detection_time > replay_time - 86400 AND detection_time <= replay_time
    GROUP BY ship_id
) AS radar ON radar.ship_id = s.ship_id
WHERE r.rule NOT IN ('radar_cable_proximity', 'critical_infrastructure_proximity') OR s.kind = 'dark'
"""

RADAR_SUMMARY = """
SELECT c.ship_id, c.detection_id, c.scene_id,
       strftime('%Y-%m-%dT%H:%M:%fZ', c.detection_time, 'unixepoch') AS detection_time_utc,
       c.is_vessel, c.detection_confidence, c.lat, c.lon, c.length_m,
       r.rule, e.score, CASE WHEN e.score IS NULL THEN 'Unavailable' ELSE 'Scored' END AS status,
       e.confidence, COALESCE(e.reason,
           CASE WHEN c.is_vessel IS NOT 1 THEN 'Radar classifier did not label the contact as a vessel'
                ELSE r.unavailable_reason END) AS reason,
       e.evidence
FROM dark_radar_contacts AS c CROSS JOIN rules AS r
LEFT JOIN risk_events AS e ON e.ship_id = c.ship_id AND e.rule = r.rule
    AND e.end_time = c.detection_time AND json_extract(e.evidence, '$.detection_id') = c.detection_id
WHERE r.rule IN ('radar_cable_proximity', 'critical_infrastructure_proximity')
"""


def finish_database(db, tracks, replay_time, earliest, latest):
    db.execute("INSERT INTO replay VALUES (?, ?, ?)", (replay_time, earliest, latest))
    db.executescript("""
        CREATE INDEX risk_events_by_end ON risk_events(end_time);
        CREATE INDEX risk_events_by_ship_rule ON risk_events(ship_id, rule, end_time);
        CREATE TABLE vessel_coverage (
            ship_id TEXT NOT NULL REFERENCES ships, first_time REAL NOT NULL, last_time REAL NOT NULL
        );
    """)
    db.executemany(
        "INSERT INTO vessel_coverage VALUES (?, ?, ?)",
        ((ship, segment[0].time, segment[-1].time) for ship, track in tracks.items()
         for segment in track_segments(track)),
    )
    db.execute("CREATE INDEX vessel_coverage_by_time ON vessel_coverage(last_time)")
    db.execute("CREATE VIEW vessel_risk_scores AS " + SUMMARY)
    db.execute("CREATE VIEW dark_radar_risk_scores AS " + RADAR_SUMMARY)


def write_summary(db, path, query="SELECT * FROM vessel_risk_scores ORDER BY ship_id, rule"):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = db.execute(query)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False,
    ) as output:
        temporary = Path(output.name)
        try:
            writer = csv.writer(output)
            writer.writerow(column[0] for column in rows.description)
            writer.writerows(rows)
            output.close()
            os.replace(temporary, path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def run(source, layers, output, summary, radar_summary, requested_time):
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_path = tempfile.mkstemp(dir=output.parent, suffix=".sqlite")
    os.close(descriptor)
    temporary = Path(temp_path)
    try:
        with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as inputs:
            inputs.row_factory = sqlite3.Row
            ships, tracks = get_inputs(inputs)
            if not tracks:
                raise ValueError("No usable AIS tracks in the GeoGuard database")
            earliest = min(track[0].time for track in tracks.values())
            latest = max(track[-1].time for track in tracks.values())
            replay_time = latest if requested_time is None else requested_time
            geo = Geography(layers)
            scenes = get_scenes(source.parent / "scenes")
            print(f"Loaded {len(ships):,} identities and {len(tracks):,} AIS tracks", flush=True)
            with closing(sqlite3.connect(temporary)) as db, db:
                db.execute("PRAGMA foreign_keys = ON")
                db.executescript(SCHEMA)
                db.executemany("INSERT INTO ships VALUES (?, ?, ?, ?, ?)",
                               ((s["ship_id"], s["mmsi"], s["name"], s["ship_type"], s["kind"])
                                for s in ships.values()))
                db.executemany("INSERT INTO rules VALUES (?, ?)", (RULES | RADAR_RULES).items())
                events = Events(db)
                clean_tracks(tracks, db)
                print("Scoring movement and track geometry", flush=True)
                movement(tracks, ships, geo, events)
                print("Scoring cable-corridor activity and offshore encounters", flush=True)
                cables(tracks, geo, events)
                encounters(tracks, ships, geo, events)
                print("Evaluating prior trips, regional coverage, and Sentinel-1 matches", flush=True)
                score_history(tracks, ships, geo, events, track_segments, dimensions, percentile, ramp)
                satellite(inputs, tracks, ships, scenes, events)
                print("Scoring dark radar contacts near cables and offshore infrastructure", flush=True)
                score_dark_contacts(inputs, layers, events, timestamp)
                events.flush()
                finish_database(db, tracks, replay_time, earliest, latest)
        os.replace(temporary, output)
        with closing(sqlite3.connect(output)) as db:
            write_summary(db, summary)
            write_summary(db, radar_summary,
                          "SELECT * FROM dark_radar_risk_scores ORDER BY detection_time_utc, detection_id, rule")
            status = Counter(dict(db.execute("SELECT status, COUNT(*) FROM vessel_risk_scores GROUP BY status")))
            print(f"Replay {iso(replay_time)} | {status['Scored']:,} scored | "
                  f"{status['Unavailable']:,} unavailable", flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Calculate GeoGuard vessel risk scores.")
    parser.add_argument("--source", type=Path, default=Path("geoguard_data/geoguard.sqlite"))
    parser.add_argument("--layers", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("geoguard_data/risk_scores.sqlite"))
    parser.add_argument("--csv", type=Path, default=Path("geoguard_data/vessel_risk_scores.csv"))
    parser.add_argument("--radar-csv", type=Path, help="All dark radar contacts and their proximity scores")
    parser.add_argument("--at", type=timestamp, help="UTC replay timestamp, default latest AIS report")
    parser.add_argument("--summary-only", action="store_true", help="Update the replay view and export an existing run")
    args = parser.parse_args()
    radar_csv = args.radar_csv or args.csv.with_name("dark_radar_risk_scores.csv")
    paths = [path.resolve() for path in (args.source, args.output, args.csv, radar_csv)]
    if len(set(paths)) != len(paths):
        parser.error("Input database, score database and CSVs must use different paths")
    try:
        if args.summary_only:
            with closing(sqlite3.connect(args.output.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
                if args.at is not None:
                    db.execute("UPDATE replay SET replay_time = ?", (args.at,))
                write_summary(db, args.csv)
                if args.radar_csv is not None:
                    write_summary(db, radar_csv,
                                  "SELECT * FROM dark_radar_risk_scores ORDER BY detection_time_utc, detection_id, rule")
            return
        run(args.source, args.layers, args.output, args.csv, radar_csv, args.at)
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"Scoring failed: {error}\n")


if __name__ == "__main__":
    main()
