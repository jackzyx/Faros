"""How far each dark ship could have gone: its reach area.

For every dark ship, the sea it could reach 5 and 10 hours after the radar saw
it. Two areas per time:
  fast   9 in 10 ships of that size would still be inside this one
  top    almost no ship of that size goes further than this

The speeds come from our own AIS paths: how fast ships of each size class
actually travel. The distance is measured over water, on a 1 km grid, so the
area bends around land and does not jump across it the way a circle would.

Written at the end of `python -m ai.run`:
  output\\reach.geojson     the areas, to draw on the map
  table `reach` in output\\geoguard.sqlite   the same without the shapes
"""
from __future__ import annotations

import os
import sqlite3

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from shapely.geometry import shape
from shapely.ops import unary_union
from skimage.graph import MCP_Geometric

from preprocessing.ais.run import UTM

HOURS = (5, 10)
CELL = 1000.0                               # grid cell, metres
SIZES = [0, 30, 80, 150, 250, 1000]         # ship length classes, metres
AROUND = (1.0, 53.0, 19.0, 60.0)            # lon/lat box the grid covers: Danish waters and what lies around them


# How fast ships of each size class travel when they are under way (knots):
# `fast` is the speed 9 in 10 stay below, `top` the speed 99 in 100 stay below.
def speeds_by_size(con) -> pd.DataFrame:
    p = pd.read_sql("select p.sog, s.length from positions p join ships s on s.ship_id = p.ship_id where s.length > 0", con)
    p["sog"] = pd.to_numeric(p["sog"], errors="coerce")
    p = p[p["sog"].between(1, 40)]
    by = p.groupby(pd.cut(p["length"], SIZES), observed=False)["sog"]
    return pd.DataFrame({"fast": by.quantile(0.9), "top": by.quantile(0.99)}).round(1)


# A 1 km grid of the sea around Danish waters. Returns (cost, transform):
# cost is 1 on water and infinite on land, so paths cannot cross land.
def sea_grid(dataset: str):
    land = gpd.read_file(os.path.join(dataset, "coastline", "ne_10m_land.shp"), bbox=AROUND).clip(AROUND).to_crs(UTM)
    x0, y0, x1, y1 = gpd.GeoSeries.from_xy([AROUND[0], AROUND[2]], [AROUND[1], AROUND[3]], crs=4326).to_crs(UTM).total_bounds
    x0, y0, x1, y1 = x0 - 150e3, y0 - 50e3, x1 + 150e3, y1 + 50e3
    transform = from_origin(x0, y1, CELL, CELL)
    size = (int((y1 - y0) / CELL), int((x1 - x0) / CELL))
    is_land = rasterize(land.geometry, out_shape=size, transform=transform, fill=0, default_value=1, dtype="uint8")
    return np.where(is_land == 1, np.inf, 1.0), transform


# The reach areas of all dark ships. Returns the path of the GeoJSON file.
def build_reach(output: str, dataset: str) -> str | None:
    db = os.path.join(output, "geoguard.sqlite")
    con = sqlite3.connect(db)
    dark = pd.read_sql("select ship_id, last_s1_lat lat, last_s1_lon lon, radar_length from ships where dark = 1", con)
    if dark.empty:
        con.close()
        return None
    speeds = speeds_by_size(con)
    cost, transform = sea_grid(dataset)
    paths = MCP_Geometric(cost, fully_connected=True)
    xy = gpd.GeoSeries.from_xy(dark["lon"], dark["lat"], crs=4326).to_crs(UTM)
    water = np.argwhere(np.isfinite(cost))

    rows = []
    for ship, pt in zip(dark.itertuples(), xy):
        col, row = ~transform * (pt.x, pt.y)
        start = water[np.argmin((water[:, 0] - row) ** 2 + (water[:, 1] - col) ** 2)]  # the nearest water cell
        km = paths.find_costs([tuple(start)])[0] * CELL / 1000                          # distance over water to every cell
        kn = speeds.loc[speeds.index[np.searchsorted(SIZES[1:], ship.radar_length)]]
        for hours in HOURS:
            for level in ("fast", "top"):
                limit = kn[level] * 1.852 * hours
                inside = (km <= limit).astype("uint8")
                area = unary_union([shape(g) for g, _ in shapes(inside, mask=inside == 1, transform=transform)]).simplify(1.5 * CELL)
                rows.append(dict(ship_id=ship.ship_id, hours=hours, level=level, speed_kn=kn[level], reach_km=round(limit),
                                 area_km2=round(int(inside.sum()) * (CELL / 1000) ** 2), geometry=area))

    reach = gpd.GeoDataFrame(rows, crs=UTM).to_crs(4326)
    out = os.path.join(output, "reach.geojson")
    reach.to_file(out, driver="GeoJSON", COORDINATE_PRECISION=4)  # 4 decimals is about 10 m: keeps the file small
    con.execute("drop table if exists reach")
    pd.DataFrame(reach.drop(columns="geometry")).to_sql("reach", con, index=False)
    con.commit()
    con.close()
    print(f"    reach areas for {len(dark)} dark ships at {' and '.join(str(h) for h in HOURS)} hours -> {out}")
    return out
