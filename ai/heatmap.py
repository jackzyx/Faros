"""Where each dark ship is heading: probability maps inside its reach area.

The same maps are made for a ship with AIS whose signal fell silent inside
coverage while it was sailing (risk.py: silences). They start at its last
position, with its true length and course, and its own path is not used. If it
was heard again, index.json says where and when: the answer the map can be
checked against.

Two kinds of map per ship, on a 2 km grid of sea:

  path      Which waters it will pass through in the next 10 hours. The value
            of a cell is the chance, in %, that the ship passes through it. It
            is strongest at the ship and runs out along the lanes.
  location  Where it is exactly 1, 2, ... 10 hours after the sighting: one map
            per hour, for a time slider. The value is relative, on one scale
            for all ten hours: 100 is the hottest spot of the first hour. So
            the map is hot and tight at first, then spreads and cools: the
            spot at the sighting fades a little each hour while the warm area
            moves out along the lanes and widens. The levels are spaced by
            factors (0.05 to 80), so colour them on a log scale.

Each map mixes two estimates:
  1. What real ships did. Past AIS ships that sailed within 3 km of the same
     spot are looked up and followed for the next 10 hours. Ships that went the
     same way as the dark ship's heading count most, ships that went the other
     way less, and ships that stayed put count too.
  2. A simple model, for places with few past ships: part of the chance stays
     at the sighting (about 1 ship in 4 seen by the radar is not moving), the
     rest goes out along the bearing, as fast as ships of that size travel,
     wider when the bearing is less certain.
Twenty past ships weigh as much as the model. Nothing is placed on land or
beyond the ship's top-speed reach.

The dark ship's speed is unknown, so no part of the way is ruled out. A share
of the chance stays at the sighting (it stopped): the share of ships with AIS
that were measured to be still within 3 km, which falls slowly with the hours.
Each past ship is followed at its own speed and also slower and faster, from a
quarter of it to one and a half times. That keeps the water between the ship
and the far end of its reach on the map.

Written at the end of `python -m ai.run`:
  output\\heatmaps\\<ship_id>.geojson   the maps of one ship as graded bands. Each
        band has kind (path, location or reach), hours, level and area_km2; a
        band covers every cell at or above its level, so draw them from low to
        high. The reach bands (level 0, one per hour) are the outer limit at
        that hour: the heatmap of the same hour always lies inside it.
  output\\heatmaps\\<ship_id>.points.geojson   the location maps as numbers: one
        point per 4 km cell, whose `heat` list holds its value (0 to 100) at
        every half hour from 0.5 to 10 hours. This is what a frontend heatmap
        layer reads; mixing two neighbouring values gives a smooth slider.
  output\\heatmaps\\index.json  the ships (with `why`: seen by radar with no AIS, or
        AIS fell silent; and `time`, when the map starts), the time steps and, per
        time step, the share of ships still at the sighting
  output\\heatmaps\\<ship_id>\\00.png ... 19.png   the location maps as smooth,
        transparent pictures, one every half hour from 0.5 to 10 hours, all on
        the same frame. A slider fades from one picture to the next.
  output\\heatmaps\\index.js    the ships, their picture corners and the time steps
  output\\heatmaps\\viewer.html a small page that plays the slider: open it in a browser
  table `heatmap` in output\\geoguard.sqlite   one row per ship with a map, for the
        10-hour path: how many past ships it rests on, the chance of coming
        within about 2 km of a subsea cable (the grid is 2 km) and which cable
        is the likeliest, and the chance of passing through a protected sea
        area (Natura 2000 or marine protected area).
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sqlite3

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
from rasterio import Affine
from rasterio.features import rasterize, shapes
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.ops import unary_union
from skimage.graph import MCP_Geometric

from preprocessing.ais.run import UTM, add_nearest_cable, load_cables

from .reach import AROUND, CELL, SIZES, sea_grid, speeds_by_size
from .risk import prepare, silences

TIMES = np.arange(0.5, 10.5, 0.5)                  # the location maps: one every half hour, up to 10 hours
WINDOW = 10                                        # the path map covers this many hours
STEP = 2                                           # a heatmap cell is STEP km wide
PATH_LEVELS = (2, 5, 10, 20, 35, 50, 75)           # chance in % that the ship passes through
SPOT_LEVELS = (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 80)  # % of the hottest spot of the first hour
# We do not know the dark ship's speed. Each past ship is therefore followed not only at its own
# speed but also slower and faster: at these shares of it, with these weights.
PACE = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
PACE_WEIGHT = np.array([0.10, 0.15, 0.20, 0.25, 0.20, 0.10])
SPREAD = {"high": 20, "medium": 30, "low": 45, "guess": 70}       # width of the direction cone, degrees
TRUST = {"high": 1.0, "medium": 0.8, "low": 0.5, "guess": 0.2}    # how much of heading_chance to believe
ACROSS = {"high": 0.1, "medium": 0.2, "low": 0.35, "guess": 0.5}  # weight of past ships that crossed the bearing


# The size class (0 to 4) of a ship length in metres.
def _size(length):
    return np.minimum(np.searchsorted(SIZES[1:], length), len(SIZES) - 2)


# Turn a map into graded bands: for each level, the outline of all cells at or
# above it. Returns (level, area in km2, shape) for every level that occurs.
def _bands(values: np.ndarray, levels, grid) -> list:
    rows, cols = np.nonzero(values >= levels[0])
    if len(rows) == 0:
        return []
    r0, c0 = rows.min(), cols.min()
    part = values[r0:rows.max() + 1, c0:cols.max() + 1]
    here = grid * Affine.translation(c0, r0)
    out = []
    for level in levels:
        inside = (part >= level).astype("uint8")
        if inside.any():
            area = unary_union([shape(g) for g, _ in shapes(inside, mask=inside == 1, transform=here)]).simplify(STEP * 500)
            out.append((level, int(inside.sum()) * STEP * STEP, area))
    return out


# Save the location maps of one ship as transparent pictures, one per time step, all on the
# same web-map frame, so a slider can fade smoothly from one to the next. Returns the
# corners of the pictures as [[south, west], [north, east]].
#
# The colours are made to be read, not measured. On a true scale the spot at the sighting
# is always the densest point (a quarter of ships never leave it), so nothing else would
# ever turn red. Here the two parts are coloured separately:
#   `sailing`  where it is if it kept sailing: red at its hottest place at every step,
#              a little cooler as the hours pass and the area spreads
#   `spot`     the place it was seen: strong at first, fading to under half by the end
# The true proportions are in the bands of the .geojson file and in index.js (STILL).
def _frames(sailing: list, spot: np.ndarray, extent: np.ndarray, grid, folder: str) -> list:
    rows, cols = np.nonzero(extent)  # the reach at the last step: the widest area
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    here = grid * Affine.translation(c0, r0)
    left, top = here * (0, 0)
    right, bottom = here * (c1 - c0, r1 - r0)
    web, w, h = calculate_default_transform(f"EPSG:{UTM}", "EPSG:3857", c1 - c0, r1 - r0, left=left, bottom=bottom, right=right, top=top,
                                            resolution=1800)  # about 1 km per pixel at this latitude
    os.makedirs(folder, exist_ok=True)
    colours = matplotlib.colormaps["YlOrRd"]
    steps = []
    for n, (p, hours) in enumerate(zip(sailing, TIMES)):
        late = hours / TIMES[-1]  # 0 at the start, 1 at the last step
        part = p[r0:r1, c0:c1] / max(p.max(), 1e-12)
        shown = np.maximum(np.sqrt(part) * (1 - 0.35 * late), spot[r0:r1, c0:c1] * (1 - 0.6 * late))
        steps.append(shown)
        v = np.zeros((h, w), np.float32)
        reproject(shown.astype(np.float32), v, src_transform=here, src_crs=f"EPSG:{UTM}",
                  dst_transform=web, dst_crs="EPSG:3857", resampling=Resampling.bilinear)
        rgba = (colours(np.clip(v, 0, 1)) * 255).astype(np.uint8)
        rgba[..., 3] = np.where(v >= 0.04, 70 + 180 * np.clip(v, 0, 1), 0).astype(np.uint8)
        Image.fromarray(rgba).save(os.path.join(folder, f"{n:02d}.png"), optimize=True)

    # The same values as numbers, for a frontend that draws its own heatmap: one GeoJSON point
    # per 4 km cell, with `heat` holding its value (0 to 100) at every time step.
    cube = np.stack(steps)
    t, hh, ww = cube.shape
    cube = cube[:, :hh // 2 * 2, :ww // 2 * 2].reshape(t, hh // 2, 2, ww // 2, 2).mean(axis=(2, 4))
    rr, cc = np.nonzero(cube.max(axis=0) >= 0.05)
    x, y = here * (cc * 2 + 1.0, rr * 2 + 1.0)  # the centre of each 4 km cell
    lon, lat = Transformer.from_crs(UTM, 4326, always_xy=True).transform(x, y)
    heat = np.round(cube[:, rr, cc].T * 100).astype(int)
    points = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(a, 4), round(b, 4)]}, "properties": {"heat": v.tolist()}}
              for a, b, v in zip(lon, lat, heat)]
    with open(folder + ".points.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "hours": [float(s) for s in TIMES], "features": points}, f, separators=(",", ":"))

    west, north = web * (0, 0)
    east, south = web * (w, h)
    lon, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform([west, east], [south, north])
    return [[round(lat[0], 5), round(lon[0], 5)], [round(lat[1], 5), round(lon[1], 5)]]


# Build the maps of all dark ships and of the ships whose AIS fell silent. Returns the folder they were written to.
def build_heatmap(output: str, dataset: str) -> str | None:
    con = sqlite3.connect(os.path.join(output, "geoguard.sqlite"))
    starts = pd.read_sql("select ship_id, last_s1_time time, last_s1_lat lat, last_s1_lon lon, radar_length, heading_deg, heading_chance, "
                         "bearing_confidence, cable, cable_km from ships where dark = 1", con).assign(why="no AIS: seen by radar")
    cables = load_cables(dataset)
    # A ship whose AIS fell silent inside coverage while it was sailing (risk.py: silences) gets the same maps,
    # from its last position. There we know its length and its course. Its latest silence, if it had several.
    quiet = silences(prepare(pd.read_sql("select ship_id, time, lat, lon, sog, cog, nav_status from positions", con),
                             pd.read_sql("select * from ships", con), dataset)[0], dataset)
    quiet = add_nearest_cable(quiet.sort_values("t").drop_duplicates("ship_id", keep="last"), cables)
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    starts = pd.concat([starts, pd.DataFrame(dict(
        ship_id=quiet["ship_id"], time=quiet["t"].dt.strftime(stamp), lat=quiet["lat"], lon=quiet["lon"], radar_length=quiet["length"],
        heading_deg=quiet["cog"], heading_chance=1.0, bearing_confidence="high", cable=quiet["cable"], cable_km=quiet["cable_km"],
        why="AIS fell silent", silent_hours=quiet["hours"].round(1), back_time=quiet["back_time"].dt.strftime(stamp),
        back_lat=quiet["back_lat"], back_lon=quiet["back_lon"]))], ignore_index=True)
    if starts.empty:
        con.close()
        return None
    to_m = Transformer.from_crs(4326, UTM, always_xy=True)

    # the sea grid (2 km), the cells within 1 km of each cable, the cells inside a protected area
    cost, fine = sea_grid(dataset)
    cost, grid = cost[::STEP, ::STEP], fine * Affine.scale(STEP)
    step_m = CELL * STEP
    water = np.isfinite(cost)
    rr, cc = np.indices(cost.shape)
    gx, gy = grid.c + (cc + 0.5) * step_m, grid.f - (rr + 0.5) * step_m
    cable_id = rasterize([(g.buffer(1000), i + 1) for i, g in enumerate(cables.geometry)], out_shape=cost.shape, transform=grid,
                         fill=0, dtype="int32", all_touched=True)
    areas = pd.concat([gpd.read_file(f, bbox=AROUND)[["geometry"]] for f in glob.glob(os.path.join(dataset, "fishing_restrictions", "*.geojson"))])
    protected = rasterize(areas.to_crs(UTM).geometry, out_shape=cost.shape, transform=grid, fill=0, default_value=1, dtype="uint8") == 1

    # the AIS paths: metres, seconds, grid cell and size class of every position
    pos = pd.read_sql("select p.ship_id, p.time, p.lat, p.lon, p.sog, p.cog, s.length from positions p "
                      "join ships s on s.ship_id = p.ship_id", con)
    pos["t"] = (pd.to_datetime(pos["time"], utc=True, format="ISO8601") - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype("int64")
    pos["sog"], pos["cog"] = pd.to_numeric(pos["sog"], errors="coerce"), pd.to_numeric(pos["cog"], errors="coerce")
    pos["x"], pos["y"] = to_m.transform(pos["lon"].values, pos["lat"].values)
    pos["r"], pos["c"] = ((grid.f - pos["y"]) / step_m).astype(int), ((pos["x"] - grid.c) / step_m).astype(int)
    pos = pos[pos["r"].between(0, cost.shape[0] - 1) & pos["c"].between(0, cost.shape[1] - 1)].sort_values(["ship_id", "t"]).reset_index(drop=True)
    pos["size"] = _size(pos["length"].fillna(0))
    tracks = {k: (g["t"].values, g["r"].values, g["c"].values) for k, g in pos.groupby("ship_id")}
    tree = cKDTree(pos[["x", "y"]].values)
    # How many of the ships the radar saw (the ones with AIS) are still within 3 km of that spot,
    # hour by hour. Measured, not assumed: it starts near 3 in 10 and falls slowly, because the
    # ships that stay are mostly at anchor.
    met = pd.read_sql("select ship_id, time_utc, lat, lon from sightings where status = 'matched'", con)
    met["t0"] = (pd.to_datetime(met["time_utc"], utc=True, format="ISO8601") - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype("int64")
    met["sx"], met["sy"] = to_m.transform(met["lon"].values, met["lat"].values)
    by_time = pos[["ship_id", "t", "x", "y"]].sort_values("t")
    still = []
    for hours in TIMES:
        m = pd.merge_asof(met.assign(target=met["t0"] + int(hours * 3600)).sort_values("target"), by_time, left_on="target", right_on="t",
                          by="ship_id", direction="nearest", tolerance=900)
        still.append(float((np.hypot(m["x"] - m["sx"], m["y"] - m["sy"]) <= 3000).mean()))

    # for every time step and every pace: how many seconds after the sighting to look a past ship up
    look = (3600 * np.outer(TIMES, PACE)).ravel()
    look_hour, look_weight = np.repeat(np.arange(len(TIMES)), len(PACE)), np.tile(PACE_WEIGHT, len(TIMES))

    # how fast ships of each size class go: the share at each knot, and the share going at least that fast
    speed, at_least = {}, {}
    for k in range(len(SIZES) - 1):
        v = pos.loc[(pos["size"] == k) & pos["sog"].between(1, 40), "sog"]
        speed[k] = gaussian_filter(np.histogram(v, bins=np.arange(0, 42))[0].astype(float), 1) + 1e-9
        at_least[k] = 1 - np.concatenate([[0], np.cumsum(speed[k])[:-1]]) / speed[k].sum()
    seen = pd.read_sql("select radar_length_m len, ais_speed_kn v from sightings where status = 'matched' and ais_speed_kn is not null", con)
    stopped = {k: float((seen["v"] <= 1)[_size(seen["len"]) == k].mean() if (_size(seen["len"]) == k).sum() >= 20 else (seen["v"] <= 1).mean())
               for k in range(len(SIZES) - 1)}
    top = speeds_by_size(con)["top"].values

    paths = MCP_Geometric(cost, fully_connected=True)
    wet = np.argwhere(water)
    dx, dy = to_m.transform(starts["lon"].values, starts["lat"].values)
    nearby = tree.query_ball_point(np.column_stack([dx, dy]), 3000)
    folder = os.path.join(output, "heatmaps")
    shutil.rmtree(folder, ignore_errors=True)  # no maps left over from ships that are no longer on the list
    os.makedirs(folder)
    table, index = [], []
    for ship, x0, y0, idx in zip(starts.itertuples(), dx, dy, nearby):
        col, row = ~grid * (x0, y0)
        start = wet[np.argmin((wet[:, 0] - row) ** 2 + (wet[:, 1] - col) ** 2)]
        km = paths.find_costs([tuple(start)])[0] * STEP  # distance over water to every cell
        km = np.where(np.isfinite(km), km, 1e9)
        here = km <= 3
        size = int(_size(ship.radar_length))
        conf = ship.bearing_confidence if ship.bearing_confidence in SPREAD else "guess"
        heading = ship.heading_deg if np.isfinite(ship.heading_deg) else 0.0
        chance = 0.5 + ((ship.heading_chance if np.isfinite(ship.heading_chance) else 0.5) - 0.5) * TRUST[conf]

        # the direction curve: the chance per radian of leaving in each of the 360 directions
        deg = np.radians(np.arange(360) - heading)
        tight = 1 / np.radians(SPREAD[conf]) ** 2
        curve = chance * np.exp(tight * (np.cos(deg) - 1)) + (1 - chance) * np.exp(tight * (np.cos(deg - np.pi) - 1))
        curve /= curve.sum() * np.radians(1)
        way = (np.degrees(np.arctan2(gx - x0, gy - y0)) % 360).astype(int) % 360  # the direction of every cell from the ship
        cone = curve[way]

        # past ships at this spot: one entry per ship per 6 hours, weighted by which way they went
        e = pos.iloc[idx]
        e = e[e["ship_id"] != ship.ship_id]  # a silent ship's own path would give the answer away
        e = e.assign(block=e["t"] // 21600).drop_duplicates(["ship_id", "block"])
        if (e["size"] == size).sum() >= 15:
            e = e[e["size"] == size]
        same = np.cos(np.radians(e["cog"].fillna(0) - heading))
        e = e.assign(w=np.where(e["sog"].fillna(0) < 1, 0.5, np.where(same > 0.7, chance, np.where(same < -0.7, 1 - chance, ACROSS[conf]))))
        share = len(e) / (len(e) + 20)
        feats = []

        # ---- the path over the next WINDOW hours -------------------------------------------
        visits, crossed, any_cable, in_area, total = np.zeros(cost.shape), np.zeros(len(cables) + 1), 0.0, 0.0, 0.0
        piles = np.zeros((len(TIMES),) + cost.shape)  # for the location maps: where the past ships were, at every pace
        for sid, t0, w in zip(e["ship_id"].values, e["t"].values, e["w"].values):
            t, r, c = tracks[sid]
            if len(t) < 2:
                continue
            i0, i1, i2 = np.searchsorted(t, [t0, t0 + WINDOW * 3600, t0 + 1.5 * WINDOW * 3600])
            cells = np.unique(r[i0:i1] * cost.shape[1] + c[i0:i1])
            cr, cl = cells // cost.shape[1], cells % cost.shape[1]
            visits[cr, cl] += w
            # a faster ship would get further along the same route: count the next stretch at less weight
            further = np.setdiff1d(np.unique(r[i1:i2] * cost.shape[1] + c[i1:i2]), cells)
            visits[further // cost.shape[1], further % cost.shape[1]] += 0.4 * w
            j = np.clip(np.searchsorted(t, t0 + look), 1, len(t) - 1)
            j = np.where(np.abs(t[j - 1] - (t0 + look)) < np.abs(t[j] - (t0 + look)), j - 1, j)
            hit = np.abs(t[j] - (t0 + look)) <= 600
            np.add.at(piles, (look_hour[hit], r[j[hit]], c[j[hit]]), w * look_weight[hit])
            ids = np.unique(cable_id[cr, cl])
            crossed[ids[ids > 0]] += w
            any_cable += w * bool((ids > 0).any())
            in_area += w * bool(protected[cr, cl].any())
            total += w
        seen_path = np.minimum(gaussian_filter(visits / max(total, 1e-9), 0.7) * 1.6, 1.0)  # share of past ships through each cell
        fast_enough = at_least[size][np.clip((km / (1.852 * WINDOW)).astype(int), 0, 40)]
        model_path = np.where(water, (1 - stopped[size]) * np.minimum(cone * STEP / np.maximum(km, STEP), 1.0) * fast_enough, 0.0)
        path = share * seen_path + (1 - share) * model_path
        path[here] = 1.0  # the ship is certainly where it was seen
        path[(km > top[size] * 1.852 * WINDOW) | ~water] = 0.0
        feats += [dict(kind="path", hours=WINDOW, level=lv, area_km2=a, geometry=g) for lv, a, g in _bands(path * 100, PATH_LEVELS, grid)]

        # the chance of crossing a cable or a protected area: for the model, the best case in each direction
        sel = water & (km < 1e8)
        reach_dir = np.zeros((len(cables) + 1, 360))
        np.maximum.at(reach_dir, (cable_id[sel], way[sel]), fast_enough[sel])
        area_dir = np.zeros(360)
        np.maximum.at(area_dir, way[sel & protected], fast_enough[sel & protected])
        along = (1 - stopped[size]) * curve * np.radians(1)
        per_cable = share * crossed / max(total, 1e-9) + (1 - share) * (reach_dir * along).sum(axis=1)
        per_cable[0] = 0.0
        cable_chance = share * any_cable / max(total, 1e-9) + (1 - share) * (reach_dir[1:].max(axis=0) * along).sum()
        likeliest, likeliest_chance = (cables["cable"].iloc[per_cable.argmax() - 1], per_cable.max()) if per_cable.max() > 0 else (None, 0.0)
        if ship.cable_km <= 2:  # it was seen right at a cable
            cable_chance, likeliest, likeliest_chance = 1.0, ship.cable, 1.0
        area_chance = 1.0 if protected[tuple(start)] else share * in_area / max(total, 1e-9) + (1 - share) * (area_dir * along).sum()
        table.append(dict(ship_id=ship.ship_id, why=ship.why, time=ship.time, lat=round(ship.lat, 5), lon=round(ship.lon, 5),
                          past_ships=len(e), cable_chance=round(float(min(cable_chance, 1)), 2), likeliest_cable=likeliest,
                          likeliest_cable_chance=round(float(min(likeliest_chance, 1)), 2), protected_chance=round(float(min(area_chance, 1)), 2)))

        # ---- the location, hour by hour ----------------------------------------------------
        maps, sailing = [], []
        for n, hours in enumerate(TIMES):
            # it kept sailing: the simple model, and where the past ships were (the blur grows with the hours)
            sail = np.where(water, speed[size][np.clip((km / (1.852 * hours)).astype(int), 0, 40)] * cone / np.maximum(km, STEP), 0.0)
            sail /= sail.sum()
            pile = np.where(water, gaussian_filter(piles[n], (3 + 0.8 * hours) / STEP), 0.0)
            moving = share * pile / pile.sum() + (1 - share) * sail if pile.sum() > 0 else sail
            # it is still where it was seen: the measured share for that hour, which falls slowly
            p = gaussian_filter(still[n] * here / here.sum() + (1 - still[n]) * moving, 1)  # soften the edges
            within = water & (km <= top[size] * 1.852 * hours)  # the reach at this time: it cannot be further
            p[~within] = 0.0
            maps.append(p)
            sailing.append(np.where(within, gaussian_filter(moving, 1), 0.0))  # the sailing part alone, for the pictures
            if float(hours).is_integer():
                feats += [dict(kind="reach", hours=int(hours), level=0.0, area_km2=a, geometry=g) for _, a, g in _bands(within.astype(float), (1,), grid)]
        peak = max(p.max() for p in maps)  # one scale for all times: 100 is the hottest spot of the first map
        for hours, p in zip(TIMES, maps):
            if float(hours).is_integer():  # the bands are kept for whole hours; the pictures below cover every half hour
                feats += [dict(kind="location", hours=int(hours), level=lv, area_km2=a, geometry=g) for lv, a, g in _bands(p / peak * 100, SPOT_LEVELS, grid)]
        spot = gaussian_filter(here.astype(float), 1.5)
        entry = dict(id=ship.ship_id, why=ship.why, time=ship.time, lat=round(ship.lat, 5), lon=round(ship.lon, 5), length=round(ship.radar_length),
                     bearing=conf, bounds=_frames(sailing, spot / spot.max(), within, grid, os.path.join(folder, ship.ship_id)))
        if ship.why == "AIS fell silent":  # how long it stayed silent, and where it was heard again (if it was): the answer to check the map against
            entry["silent_hours"] = ship.silent_hours
            if isinstance(ship.back_time, str):
                entry.update(back_time=ship.back_time, back_lat=round(ship.back_lat, 5), back_lon=round(ship.back_lon, 5))
        index.append(entry)

        gpd.GeoDataFrame(feats, crs=UTM).to_crs(4326).to_file(os.path.join(folder, f"{ship.ship_id}.geojson"), driver="GeoJSON", COORDINATE_PRECISION=4)

    con.execute("drop table if exists heatmap")
    pd.DataFrame(table).to_sql("heatmap", con, index=False)
    con.commit()
    con.close()
    # the list of ships and time steps for the slider, and a small page that plays it
    with open(os.path.join(folder, "index.js"), "w") as f:
        f.write("window.HOURS = " + json.dumps([float(t) for t in TIMES]) + ";\n")
        f.write("window.STILL = " + json.dumps([round(s, 3) for s in still]) + ";  // share of ships still at the sighting, per time step\n")
        f.write("window.SHIPS = " + json.dumps(index) + ";\n")
    with open(os.path.join(folder, "index.json"), "w") as f:  # the same list as plain numbers
        json.dump(dict(hours=[float(t) for t in TIMES], still=[round(s, 3) for s in still], ships=index), f, indent=1)
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "heatmap_viewer.html"), os.path.join(folder, "viewer.html"))
    print(f"    path and location maps for {int((starts['why'] != 'AIS fell silent').sum())} dark ships and "
          f"{int((starts['why'] == 'AIS fell silent').sum())} ships whose AIS fell silent -> {folder}")
    print(f"    share of ships still at the same spot: {still[1]:.0%} after 1 hour, {still[-1]:.0%} after 10")
    return folder
