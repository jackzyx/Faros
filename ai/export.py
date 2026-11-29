"""Pack what the frontend needs into one folder: output\\frontend.

Everything is numbers, GeoJSON or pictures, and every file links to the others
through `ship_id` (and `detection_id` for a single radar sighting). What is in
the folder is described in frontend_readme.md, which is copied into it as
README.md. Written at the end of `python -m ai.run`.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sqlite3

import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon

from preprocessing.ais.run import UTM, load_cables

from .reach import AROUND

# the protected sea areas the heatmap counts: file, the column that holds the name, what kind of area it is
AREAS = (("emodnet_natura2000_areas", "sitename", "Natura 2000"),
         ("emodnet_marine_protected_areas", "name", "marine protected area"),
         ("helcom_baltic_fisheries_closures", "helcom_layer", "fishing closure"))


# Save a table that has lat and lon columns as GeoJSON points.
def _points(table: pd.DataFrame, path: str):
    gpd.GeoDataFrame(table, geometry=gpd.points_from_xy(table["lon"], table["lat"]), crs=4326).to_file(path, driver="GeoJSON", COORDINATE_PRECISION=5)


# AIS times as the ship list writes them ("2024-11-15 00:02:04+00:00"), in the
# form every browser reads ("2024-11-15T00:02:04Z").
def _iso(times: pd.Series) -> pd.Series:
    return times.str.replace(" ", "T").str.replace("+00:00", "Z", regex=False)


# Build the folder. Returns its path.
def export_frontend(output: str, dataset: str) -> str:
    out = os.path.join(output, "frontend")
    shutil.rmtree(out, ignore_errors=True)
    for sub in ("pictures", "tracks", "heatmaps", "layers"):
        os.makedirs(os.path.join(out, sub))
    con = sqlite3.connect(os.path.join(output, "geoguard.sqlite"))
    ships, sightings, positions, stops, heat, scores, flags, timeline = (
        pd.read_sql(f"select * from {t}", con) for t in ("ships", "sightings", "positions", "events", "heatmap", "risk", "flags", "risk_timeline"))
    con.close()
    positions["time"] = _iso(positions["time"])
    ships["first_seen"], ships["last_seen"] = _iso(ships["first_seen"]), _iso(ships["last_seen"])
    stops["start"], stops["end"] = _iso(stops["start"]), _iso(stops["end"])

    # the radar picture of every sighting, all in one folder, named by its detection
    for src, name in zip(sightings["picture_png"], sightings["detection_id"]):
        shutil.copy(os.path.join(output, src), os.path.join(out, "pictures", f"{name}.png"))
    sightings["picture"] = "pictures/" + sightings["detection_id"] + ".png"
    _points(sightings.drop(columns=["picture_png", "picture_tif"]), os.path.join(out, "sightings.geojson"))

    # where and when the radar looked: the part of each scene inside the Danish EEZ, and what it found there
    eez = gpd.read_file(os.path.join(dataset, "eez", "denmark_eez.geojson")).union_all()
    found = sightings.groupby("scene_id")["status"].value_counts().unstack(fill_value=0)
    passes = []
    for f in sorted(glob.glob(os.path.join(output, "scenes", "*", "scene_meta.json"))):
        with open(f) as fh:
            meta = json.load(fh)
        n = found.loc[meta["product_id"]] if meta["product_id"] in found.index else {}
        passes.append({"scene_id": meta["product_id"], "time": meta["start"][:19] + "Z",
                       **{status: int(n.get(status, 0)) for status in ("matched", "dark")},
                       "geometry": Polygon(meta["footprint_lonlat"]).intersection(eez)})
    gpd.GeoDataFrame(passes, crs=4326).to_file(os.path.join(out, "radar_passes.geojson"), driver="GeoJSON", COORDINATE_PRECISION=5)

    # one point per ship object: its last known position, from AIS, or for a radar-only ship where the radar saw it
    last = positions.sort_values("time").groupby("ship_id").last()
    for col, radar in (("lat", "last_s1_lat"), ("lon", "last_s1_lon"), ("time", "last_s1_time")):
        ships[col] = ships["ship_id"].map(last[col]).fillna(ships[radar])
    ships["picture"] = ("pictures/" + ships["last_s1_picture"].str.rsplit("/", n=1).str[-1]).where(ships["last_s1_picture"].notna())
    ships["has_track"] = ships["ship_id"].map(positions["ship_id"].value_counts()).fillna(0) > 1  # a path needs two positions
    ships["has_heatmap"] = ships["ship_id"].isin(heat["ship_id"])
    # for a ship with a heatmap: the 10-hour cable and area chances. For every ship with a flag: its scores (risk.py)
    ships = ships.merge(heat.drop(columns=["why", "time", "lat", "lon"]), on="ship_id", how="left").drop(columns=["last_s1_picture"])
    ships = ships.merge(scores, on="ship_id", how="left")
    for name, table in (("risk", scores), ("flags", flags), ("risk_timeline", timeline)):  # the same as tables of their own
        table.to_csv(os.path.join(out, name + ".csv"), index=False)
    ships.to_csv(os.path.join(out, "ships.csv"), index=False)
    _points(ships.dropna(subset=["lat", "lon"]), os.path.join(out, "ships.geojson"))
    _points(stops, os.path.join(out, "stops.geojson"))

    # the AIS path of each ship: one small file per ship, a line with a time and speed for every point
    for ship_id, g in positions.sort_values("time").groupby("ship_id"):
        if len(g) > 1:
            line = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": g[["lon", "lat"]].round(5).values.tolist()},
                    "properties": {"ship_id": ship_id, "times": g["time"].tolist(), "speed_kn": pd.to_numeric(g["sog"], errors="coerce").round(1).fillna(-1).tolist()}}
            with open(os.path.join(out, "tracks", f"{ship_id}.geojson"), "w") as f:
                json.dump(line, f, separators=(",", ":"))

    # the heatmaps of the dark ships (numbers and shapes, not the preview pictures)
    for f in glob.glob(os.path.join(output, "heatmaps", "*.geojson")) + [os.path.join(output, "heatmaps", "index.json")]:
        shutil.copy(f, os.path.join(out, "heatmaps"))

    # the map layers: the work area, the cables, the pipelines, the anchorages found by risk.py, and the
    # protected areas with their outlines smoothed to 100 m
    shutil.copy(os.path.join(dataset, "eez", "denmark_eez.geojson"), os.path.join(out, "layers", "eez.geojson"))
    shutil.copy(os.path.join(output, "anchorages.geojson"), os.path.join(out, "layers", "anchorages.geojson"))
    lines = load_cables(dataset).to_crs(4326)
    for name, part in (("cables", lines[lines["cable_kind"] != "pipeline"]), ("pipelines", lines[lines["cable_kind"] == "pipeline"])):
        part.to_file(os.path.join(out, "layers", name + ".geojson"), driver="GeoJSON", COORDINATE_PRECISION=5)
    areas = []
    for name, column, kind in AREAS:
        g = gpd.read_file(os.path.join(dataset, "fishing_restrictions", name + ".geojson"), bbox=AROUND)
        if "mar_perc" in g:
            g = g[g["mar_perc"] > 0]  # Natura 2000 also lists sites on land: keep the ones with a part at sea
        outline = g.geometry.to_crs(UTM).simplify(100).to_crs(4326).set_precision(1e-5)  # snapped to the digits written, so no shape breaks in the file
        areas.append(gpd.GeoDataFrame({"name": g[column], "kind": kind}, geometry=outline))
    pd.concat(areas).to_file(os.path.join(out, "layers", "protected_areas.geojson"), driver="GeoJSON", COORDINATE_PRECISION=5)

    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend_readme.md"), os.path.join(out, "README.md"))
    print(f"    frontend folder: {len(ships):,} ships, {len(sightings):,} sightings with pictures -> {out}")
    return out
