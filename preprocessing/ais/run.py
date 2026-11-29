"""Turn the daily AIS files into one path per ship, inside the work area.

Run it from the repo folder:

  python -m preprocessing.ais.run

It reads the Danish AIS file of each day (about 19 million rows a day), keeps
ships (Class A and B) inside the Danish EEZ, and writes to output\\ais\\ :

  positions.csv   the path: one position per ship every 5 minutes
                  (mmsi, time, lat, lon, sog, cog, nav_status)
  ships.csv       one row per ship: MMSI, IMO, name, call sign, type, size,
                  first and last time heard, and every name, call sign and
                  destination it broadcast (its identity history)
  events.csv      every stop: where, how long, the nearest port and the nearest
                  line on the seabed (telecom cable, power cable or pipeline).
                  near_cable marks a stop of 30 minutes or more within 5 km of
                  one and not at a port.

Options:
  --days 2024-11-15 2024-11-19   first and last day (these are the default)
  --area file.geojson            work inside another area instead of the Danish EEZ
"""
from __future__ import annotations

import argparse
import os
import zipfile
from datetime import date, timedelta

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from preprocessing.sentinel1.run import default_dataset

COLS = {"# Timestamp": "time", "Type of mobile": "mobile", "MMSI": "mmsi", "Latitude": "lat", "Longitude": "lon",
        "Navigational status": "nav_status", "SOG": "sog", "COG": "cog", "IMO": "imo", "Callsign": "callsign",
        "Name": "name", "Ship type": "ship_type", "Cargo type": "cargo_type", "Width": "width", "Length": "length",
        "Draught": "draught", "Destination": "destination"}
STATIC = ["imo", "callsign", "name", "ship_type", "cargo_type", "width", "length", "draught", "destination"]
EMPTY = ["", "Unknown", "Undefined", "nan"]
UTM = 32632  # metres, good for all Danish waters
NEAR = shapely.box(3.0, 54.3, 17.0, 58.4)  # cables and ports are only needed around Danish waters


# The lines on the seabed around Danish waters, in metres (UTM): telecom cables, power cables
# and gas and oil pipelines. `cable` is the name of the line, `cable_kind` says which of the three.
def load_cables(dataset: str) -> gpd.GeoDataFrame:
    cables = []
    for kind, f in (("telecom", os.path.join("cables", "telecom", "telegeography_cables.geojson")),
                    ("power", os.path.join("cables", "power", "osm_submarine_power_cables.geojson")),
                    ("pipeline", os.path.join("infrastructure", "pipelines", "osm_submarine_pipelines.geojson"))):
        g = gpd.read_file(os.path.join(dataset, f), bbox=NEAR.bounds)
        g["geometry"] = g.geometry.intersection(NEAR)  # cut before projecting: far-away parts would project wrongly
        unnamed = f"unnamed {kind} cable"
        if kind == "pipeline":  # gas and oil only, and not Nord Stream: blown up in 2022, it carried no gas in these days
            g = g[g["substance"].isin(["gas", "oil"]) & ~g["operator"].fillna("").str.contains("Nord Stream")]
            unnamed = "unnamed " + g["substance"] + " pipeline"
        g["cable"] = (g["name"] if "name" in g else pd.Series(index=g.index, dtype=object)).fillna(unnamed)
        cables.append(g[~g.geometry.is_empty][["cable", "geometry"]].assign(cable_kind=kind).to_crs(UTM))
    return pd.concat(cables, ignore_index=True)


# Add the nearest cable (name, kind, distance in km) to a table that has lat and lon columns.
def add_nearest_cable(df: pd.DataFrame, cables: gpd.GeoDataFrame) -> pd.DataFrame:
    if df.empty:
        return df.assign(cable=None, cable_kind=None, cable_km=np.nan)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(df["lon"], df["lat"]), index=df.index, crs=4326).to_crs(UTM)
    near = gpd.sjoin_nearest(pts, cables, distance_col="m")
    near = near[~near.index.duplicated()]
    return df.assign(cable=near["cable"], cable_kind=near["cable_kind"], cable_km=(near["m"] / 1000).round(1))


# Read one daily AIS zip. Returns (positions, static): positions thinned to one
# per ship every 5 minutes inside the area, and every distinct static value
# (name, call sign, destination, ...) each ship broadcast, with when it was first seen.
def read_day(path: str, area) -> tuple:
    x0, y0, x1, y1 = area.bounds
    pos, static = [], []
    z = zipfile.ZipFile(path)
    with z.open([n for n in z.namelist() if n.lower().endswith(".csv")][0]) as fh:
        for c in pd.read_csv(fh, usecols=lambda k: k in COLS, dtype=str, chunksize=2_000_000, on_bad_lines="skip"):
            c = c.rename(columns=COLS)
            c = c[c["mobile"].isin(["Class A", "Class B"])]
            c["mmsi"] = pd.to_numeric(c["mmsi"], errors="coerce")
            c["lat"], c["lon"] = pd.to_numeric(c["lat"], errors="coerce"), pd.to_numeric(c["lon"], errors="coerce")
            c = c[c["mmsi"].between(200_000_000, 799_999_999) & c["lat"].between(y0, y1) & c["lon"].between(x0, x1)]
            c = c.assign(mmsi=c["mmsi"].astype("int64"),
                         time=pd.to_datetime(c["time"], format="%d/%m/%Y %H:%M:%S", errors="coerce", utc=True))
            c = c.dropna(subset=["time"])
            for k in STATIC:  # distinct static values per ship
                v = c[~c[k].fillna("").isin(EMPTY)].drop_duplicates(["mmsi", k])[["mmsi", "time", k]]
                static.append(v.rename(columns={k: "value"}).assign(field=k))
            pos.append(c.assign(bucket=c["time"].dt.floor("5min")).drop_duplicates(["mmsi", "bucket"])
                       [["mmsi", "time", "bucket", "lat", "lon", "sog", "cog", "nav_status"]])
    pos = pd.concat(pos).drop_duplicates(["mmsi", "bucket"]).drop(columns="bucket")
    pos = pos[shapely.contains_xy(area, pos["lon"].values, pos["lat"].values)]  # exactly inside the area
    static = pd.concat(static).sort_values("time").drop_duplicates(["mmsi", "field", "value"])
    return pos, static


# One row per ship: its latest identity, and its identity history as text
# ("OLD NAME | NEW NAME"). Only ships that have a position inside the area.
def build_ships(pos: pd.DataFrame, static: pd.DataFrame) -> pd.DataFrame:
    static = static[static["mmsi"].isin(pos["mmsi"].unique())].sort_values("time")
    ships = pos.groupby("mmsi").agg(first_seen=("time", "min"), last_seen=("time", "max"), positions=("time", "size"))
    for k in STATIC:
        v = static[static["field"] == k].groupby("mmsi")["value"]
        ships[k] = v.last()
        if k in ("name", "callsign", "destination"):
            ships[k + "s"] = v.agg(" | ".join)
    for k in ("width", "length", "draught"):
        ships[k] = pd.to_numeric(ships[k], errors="coerce")
    return ships.reset_index()


# Every stop: a run of positions slower than 0.5 knots lasting 30 minutes or
# more. Each stop gets the nearest port and the nearest subsea cable.
def find_stops(pos: pd.DataFrame, dataset: str) -> pd.DataFrame:
    p = pos.sort_values(["mmsi", "time"]).reset_index(drop=True)
    slow = pd.to_numeric(p["sog"], errors="coerce") < 0.5
    new = (p["mmsi"] != p["mmsi"].shift()) | (p["time"].diff() > pd.Timedelta(minutes=15)) | ~slow.shift(fill_value=False)
    p["run"] = (new & slow).cumsum()
    s = p[slow].groupby("run").agg(mmsi=("mmsi", "first"), start=("time", "min"), end=("time", "max"),
                                   lat=("lat", "median"), lon=("lon", "median"),
                                   nav_status=("nav_status", lambda x: x.mode().iloc[0] if x.notna().any() else ""))
    s["hours"] = ((s["end"] - s["start"]).dt.total_seconds() / 3600).round(2)
    s = s[s["hours"] >= 0.5].reset_index(drop=True)

    pts = gpd.GeoSeries(gpd.points_from_xy(s["lon"], s["lat"]), crs=4326).to_crs(UTM)
    ports = gpd.read_file(os.path.join(dataset, "infrastructure", "ports", "EMODnet_HA_MainPorts_Ports2025_20251210.shp"),
                          bbox=NEAR.bounds).to_crs(UTM)
    d, i = cKDTree(np.column_stack([ports.geometry.x, ports.geometry.y])).query(np.column_stack([pts.x, pts.y]))
    s["port"] = np.where(d <= 3000, ports["PORT_NAME"].values[i], "")
    s["port_km"] = (d / 1000).round(1)

    s = add_nearest_cable(s, load_cables(dataset))
    s["near_cable"] = (s["cable_km"] <= 5) & (s["port"] == "")
    return s


# Command line: all days of the window, written to output\ais\.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs=2, default=["2024-11-15", "2024-11-19"], metavar=("FIRST", "LAST"))
    ap.add_argument("--dataset", default=default_dataset(), help="the team dataset folder")
    ap.add_argument("--area", help="polygon file of the area to work in (default: the Danish EEZ in the dataset)")
    ap.add_argument("--out", default=os.path.join("output", "ais"))
    args = ap.parse_args()

    area = gpd.read_file(args.area or os.path.join(args.dataset, "eez", "denmark_eez.geojson")).union_all()
    shapely.prepare(area)
    day, last = date.fromisoformat(args.days[0]), date.fromisoformat(args.days[1])
    pos, static = [], []
    while day <= last:
        print(f"reading {day} ...")
        p, s = read_day(os.path.join(args.dataset, "ais_dk", f"aisdk-{day}.zip"), area)
        print(f"    {len(p):,} positions from {p['mmsi'].nunique():,} ships inside the area")
        pos.append(p)
        static.append(s)
        day += timedelta(days=1)
    pos = pd.concat(pos).sort_values(["mmsi", "time"])
    static = pd.concat(static).sort_values("time").drop_duplicates(["mmsi", "field", "value"])

    os.makedirs(args.out, exist_ok=True)
    pos.to_csv(os.path.join(args.out, "positions.csv"), index=False)
    ships = build_ships(pos, static)
    ships.to_csv(os.path.join(args.out, "ships.csv"), index=False)
    stops = find_stops(pos, args.dataset)
    stops.to_csv(os.path.join(args.out, "events.csv"), index=False)
    print(f"{len(ships):,} ships, {len(pos):,} positions, {len(stops):,} stops "
          f"({int(stops['near_cable'].sum())} near a cable) -> {args.out}")


if __name__ == "__main__":
    main()
