import math
from collections import defaultdict
from statistics import median

from risk_geometry import cell, segment_distance


DAY = 86400
REGION_KM = 50
MIN_HISTORY_DAYS = 7


def score_history(tracks, ships, geo, events, segments, dimensions, percentile, ramp):
    score_regions(tracks, ships, events, segments, dimensions, ramp)
    if geo.has_ports:
        score_routes(tracks, ships, geo, events, segments, dimensions, percentile, ramp)


def region_visits(points):
    start = points[0].time
    region = cell(points[0].xy, REGION_KM)
    previous = points[0]
    for point in points[1:]:
        next_region = cell(point.xy, REGION_KM)
        if next_region != region:
            if previous.time - start >= 1800:
                yield start, previous.time, region
            start, region = point.time, next_region
        previous = point
    if previous.time - start >= 1800:
        yield start, previous.time, region


def score_regions(tracks, ships, events, segments, dimensions, ramp):
    if max(p[-1].time for p in tracks.values()) - min(p[0].time for p in tracks.values()) < MIN_HISTORY_DAYS * DAY:
        return
    visits = []
    coverage = defaultdict(lambda: defaultdict(float))
    for ship, track in tracks.items():
        group = dimensions(ships[ship])
        if group is None:
            continue
        for points in segments(track):
            for a, b in zip(points, points[1:]):
                day, next_day = int(a.time // DAY), int(b.time // DAY)
                boundary = next_day * DAY
                if day == next_day:
                    coverage[ship][day] += b.time - a.time
                else:
                    coverage[ship][day] += boundary - a.time
                    coverage[ship][next_day] += b.time - boundary
            for start, end, region in region_visits(points):
                visits.append((start, end, ship, group, region))
    by_group = defaultdict(set)
    for ship in coverage:
        by_group[dimensions(ships[ship])].add(ship)
    covered_days = {ship: sorted(day for day, seconds in days.items() if seconds >= 6 * 3600)
                    for ship, days in coverage.items()}
    first_visits = {}
    for start, end, ship, group, region in visits:
        key = ship, region
        first_visits[key] = min(first_visits.get(key, math.inf), end)
    caches = {}
    for start, end, ship, group, region in visits:
        day = int(start // DAY)
        days = [past for past in covered_days[ship] if past < day]
        if len(days) < MIN_HISTORY_DAYS:
            continue
        first_visit = first_visits[ship, region] >= start
        cache_key = group, day
        if cache_key not in caches:
            caches[cache_key] = {peer for peer in by_group[group]
                                 if sum(past < day for past in covered_days[peer]) >= MIN_HISTORY_DAYS}
        peers = caches[cache_key] - {ship}
        if len(peers) < 30:
            continue
        visitation = sum(first_visits.get((peer, region), math.inf) < start for peer in peers) / len(peers)
        dwell = (end - start) / 60
        score = 100 * first_visit * (1 - ramp(visitation, .01, .10)) * ramp(dwell, 30, 120)
        events.emit(
            ship, "unusual_region", start, end, score, "medium",
            "First observed visit" if first_visit else "Previously observed region",
            grid_cell=region, region_width_km=REGION_KM, dwell_minutes=dwell, peer_vessels=len(peers),
            peer_visitation_rate=visitation, prior_covered_days=len(days), lookback_days=day - days[0],
        )


def port_trips(track, geo, segments):
    for points in segments(track):
        if len(points) < 10 or points[-1].time - points[0].time < 3600:
            continue
        stops = []
        last_port, first = None, 0
        for index, point in enumerate(points):
            is_stopped = point.status in {"at anchor", "moored", "1", "5"}
            port = geo.port(point.xy) if is_stopped and point.speed is not None and point.speed <= 1 else None
            if port != last_port:
                if last_port is not None and points[index - 1].time - points[first].time >= 1200:
                    stops.append((last_port, first, index - 1))
                last_port, first = port, index
        if last_port is not None and points[-1].time - points[first].time >= 1200:
            stops.append((last_port, first, len(points) - 1))
        for (origin, _, leave), (destination, arrive, _) in zip(stops, stops[1:]):
            if origin != destination and points[arrive].time - points[leave].time >= 1800:
                yield (origin, destination), points[leave:arrive + 1]


def thin(points, count=40):
    size = min(count, len(points))
    return [points[round(i * (len(points) - 1) / (size - 1))].xy for i in range(size)]


def offsets(points, route):
    return [min(segment_distance(point, start, end) for start, end in zip(route, route[1:]))
            for point in points]


def fit_corridor(paths, percentile):
    samples = paths[-12:]
    matrix = [[offsets(other, route) for other in samples] for route in samples]
    best = min(range(len(samples)), key=lambda i: median(
        median(values) for j, values in enumerate(matrix[i]) if j != i
    ))
    distances = sorted(distance for j, values in enumerate(matrix[best]) if j != best
                       for distance in values)
    return samples[best], max(.15, percentile(distances, .95))


def score_routes(tracks, ships, geo, events, segments, dimensions, percentile, ramp):
    trips = sorted(
        ((points[0].time, points[-1].time, ship, itinerary, points)
         for ship, track in tracks.items()
         for itinerary, points in port_trips(track, geo, segments)),
        key=lambda trip: trip[:4],
    )
    history = defaultdict(list)
    for start, end, ship, itinerary, points in trips:
        group = dimensions(ships[ship])
        prior = [(other, path) for finish, other, path in history[itinerary] if finish < start]
        own = [path for other, path in prior if other == ship]
        peers = [(other, path) for other, path in prior if other != ship and group is not None
                 and dimensions(ships[other]) == group]
        label = "Vessel history"
        routes = own
        if len(own) < 3:
            label = "Peer baseline"
            routes = [path for _, path in peers] if len({other for other, _ in peers}) >= 3 else []
        if len(routes) >= 3:
            route, width = fit_corridor(routes, percentile)
            values = offsets([point.xy for point in points], route)
            index = 0
            while index < len(points):
                if values[index] <= width:
                    index += 1
                    continue
                first = index
                while index < len(points) and values[index] > width:
                    index += 1
                offset = median(values[first:index])
                minutes = (points[index - 1].time - points[first].time) / 60
                score = 100 * ramp(offset / width, 1, 3) * ramp(minutes, 10, 45)
                events.emit(ship, "route_deviation", points[first].time, end, score, "medium", label,
                            itinerary_port_ids=itinerary, median_offset_km=offset,
                            route_width_p95_km=width, minutes_outside=minutes,
                            deviation_end_time=points[index - 1].time, baseline_trips=min(len(routes), 12))
            if all(value <= width for value in values):
                events.emit(ship, "route_deviation", start, end, 0, "medium", label,
                            itinerary_port_ids=itinerary, median_offset_km=median(values),
                            route_width_p95_km=width, minutes_outside=0, baseline_trips=min(len(routes), 12))
        history[itinerary].append((end, ship, thin(points)))
