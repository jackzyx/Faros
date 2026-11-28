import csv
import json
import math
import struct
from collections import defaultdict
from pathlib import Path


X_SCALE = 111.195 * math.cos(math.radians(56.3))
Y_SCALE = 111.195
START_BOX = (2, 53)
END_BOX = (18, 60)


def project(lon, lat):
    return lon * X_SCALE, lat * Y_SCALE


def in_area(lon, lat):
    return START_BOX[0] <= lon <= END_BOX[0] and START_BOX[1] <= lat <= END_BOX[1]


def cell(point, width):
    return math.floor(point[0] / width), math.floor(point[1] / width)


def nearby_cells(key, radius=1):
    x, y = key
    for col in range(x - radius, x + radius + 1):
        for row in range(y - radius, y + radius + 1):
            yield col, row


def segment_distance(point, start, end):
    x, y = point
    ax, ay = start
    dx, dy = end[0] - ax, end[1] - ay
    squared_length = dx * dx + dy * dy
    if not squared_length:
        return math.hypot(x - ax, y - ay)
    fraction = max(0, min(1, ((x - ax) * dx + (y - ay) * dy) / squared_length))
    return math.hypot(x - ax - fraction * dx, y - ay - fraction * dy)


def inside(point, ring):
    x, y = point
    result = False
    for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
        if (ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay):
            result = not result
    return result


class Lines:
    def __init__(self, width, search):
        self.width = width
        self.search = search
        self.buckets = defaultdict(list)

    def add(self, path, label):
        for start, end in zip(path, path[1:]):
            west, south = cell((min(start[0], end[0]) - self.search,
                                min(start[1], end[1]) - self.search), self.width)
            east, north = cell((max(start[0], end[0]) + self.search,
                                max(start[1], end[1]) + self.search), self.width)
            segment = start, end, label
            for x in range(west, east + 1):
                for y in range(south, north + 1):
                    self.buckets[x, y].append(segment)

    def distances(self, point):
        distances = {}
        for start, end, label in self.buckets.get(cell(point, self.width), ()):
            distance = segment_distance(point, start, end)
            if distance <= self.search and distance < distances.get(label, math.inf):
                distances[label] = distance
        return distances

    def within(self, point):
        return any(segment_distance(point, start, end) <= self.search
                   for start, end, _ in self.buckets.get(cell(point, self.width), ()))


def read_shapes(path):
    with path.open("rb") as source:
        source.seek(100)
        while (header := source.read(8)):
            data = source.read(struct.unpack_from(">i", header, 4)[0] * 2)
            kind, = struct.unpack_from("<i", data)
            if kind == 1:
                yield kind, struct.unpack_from("<2d", data, 4)
            elif kind in (3, 5):
                part_count, point_count = struct.unpack_from("<2i", data, 36)
                parts = list(struct.unpack_from(f"<{part_count}i", data, 44)) + [point_count]
                vertices = list(struct.iter_unpack("<2d", data[44 + 4 * part_count:]))
                yield kind, [vertices[i:j] for i, j in zip(parts, parts[1:])]


def area_paths(path):
    chunks = []
    if len(path) < 2:
        return chunks
    chunk = []
    for start, end in zip(path, path[1:]):
        if not (in_area(*start) or in_area(*end)):
            if chunk:
                chunks.append(chunk)
                chunk = []
            continue
        if not chunk:
            chunk.append(project(*start))
        chunk.append(project(*end))
    if chunk:
        chunks.append(chunk)
    return chunks


class Geography:
    def __init__(self, root):
        self.cables = Lines(4, 2)
        self.shore = Lines(8, 10)
        self.ports = defaultdict(list)
        self.has_ports = False
        self.has_shore = False
        for relative, source, radius in (
            ("cables/telecom/telegeography_cables.geojson", "TeleGeography schematic route", 2),
            ("cables/power/osm_submarine_power_cables.geojson", "OpenStreetMap mapped route", 1),
        ):
            path = root / relative
            if not path.exists():
                continue
            features = json.loads(path.read_text(encoding="utf-8"))["features"]
            for feature in features:
                geometry = feature.get("geometry")
                if not geometry or geometry["type"] not in ("LineString", "MultiLineString"):
                    continue
                properties = feature["properties"]
                name = properties.get("name") or str(properties.get("id") or properties.get("osm_id"))
                paths = geometry["coordinates"]
                if geometry["type"] == "LineString":
                    paths = [paths]
                for points in paths:
                    for chunk in area_paths(points):
                        self.cables.add(chunk, (name, source, radius))
        for path in sorted((root / "infrastructure/ports").glob("**/*Ports2025*.shp")):
            for port_id, (kind, location) in enumerate(read_shapes(path), 1):
                if kind == 1 and in_area(*location):
                    point = project(*location)
                    self.ports[cell(point, 5)].append((port_id, point))
                    self.has_ports = True
        path = root / "coastline/ne_10m_land.shp"
        if path.exists():
            for kind, rings in read_shapes(path):
                if kind == 5:
                    for ring in rings:
                        for chunk in area_paths(ring):
                            self.shore.add(chunk, None)
                            self.has_shore = True

    def port(self, point):
        distance, port = min(((math.dist(point, center), port_id)
                              for key in nearby_cells(cell(point, 5))
                              for port_id, center in self.ports.get(key, ())),
                             default=(math.inf, None))
        return port if distance <= 5 else None

    def offshore(self, point):
        return self.has_shore and not self.shore.within(point)


def get_scenes(directory):
    scenes = {}
    for path in sorted(Path(directory).glob("*/scene_meta.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        ring = [project(lon, lat) for lon, lat in metadata.get("footprint_lonlat", [])]
        if len(ring) >= 3:
            corrections = {}
            lookup = path.with_name("ais_positions.csv")
            if lookup.is_file():
                with lookup.open(encoding="utf-8", newline="") as file:
                    for row in csv.DictReader(file):
                        fields = ("ais_lon", "ais_lat", "sar_lon", "sar_lat", "ais_age_s")
                        if not all(row.get(key) for key in fields) or not row.get("mmsi"):
                            continue
                        lon, lat, sar_lon, sar_lat, age = (float(row[key]) for key in fields)
                        x, y = project(lon, lat)
                        sar_x, sar_y = project(sar_lon, sar_lat)
                        corrections[str(int(float(row["mmsi"])))] = ((x, y), (sar_x - x, sar_y - y), abs(age))
            scenes[metadata.get("product_id", path.parent.name)] = (
                ring, max(30, 3 * abs(float(metadata.get("resolution", 10)))),
                metadata["start"], metadata["stop"], corrections,
            )
    return scenes
