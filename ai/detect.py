"""Find ships in one preprocessed scene: tiles -> detector -> table of positions.

The scene is read tile by tile (800 px, 100 px overlap) straight from the
GeoTIFFs that preprocessing wrote. Each tile goes to the detector: the xView3
CNN, or CFAR as the baseline. A detection is kept only by the tile whose core
contains it, then gets its lat/lon and the exact time the radar passed over it.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from preprocessing.ais.tracks import epoch_seconds
from preprocessing.sentinel1.tiles import make_tiles

from .cfar import CfarParams, detect_chip
from .geo import SceneGeo

COLUMNS = ["detection_id", "scene_id", "time_utc", "lat", "lon", "length_m", "confidence", "method",
           "row", "col", "peak_db", "background_db", "z", "n_pixels", "is_vessel", "is_fishing"]


# Run one detector over every tile of a scene that has sea in it. method is
# "cnn" (needs `model`, an XView3Detector) or "cfar". Returns one row per ship,
# most confident first.
def detect_scene(scene_dir: str, meta: dict, method: str = "cnn", model=None,
                 cfar_params: CfarParams | None = None) -> pd.DataFrame:
    srcs = {k: rasterio.open(os.path.join(scene_dir, v)) for k, v in meta["files"].items()}
    sea_src = rasterio.open(os.path.join(scene_dir, "sea_mask.tif"))
    tiles = make_tiles(meta["height"], meta["width"])
    p = cfar_params or CfarParams()
    res = meta["resolution"]
    rows = []
    t0 = time.time()
    n_used = 0
    for i, t in enumerate(tiles):
        win = Window(t.col, t.row, t.w, t.h)
        sea = sea_src.read(1, window=win).astype(bool)
        if sea.mean() < 0.01:
            continue
        n_used += 1
        vv = srcs["vv"].read(1, window=win)
        vh = srcs["vh"].read(1, window=win) if "vh" in srcs else None
        if method == "cfar":
            dets = detect_chip(vv, vh, sea, res, p)
        else:
            depth = srcs["bathymetry"].read(1, window=win) if "bathymetry" in srcs else None
            dets = model.detect_chip(vv, vh, depth, sea)
        for d in dets:
            r, c = t.row + d["row"], t.col + d["col"]
            if not t.owns(r, c):
                continue  # the neighbouring tile reports this one
            rows.append(dict(d, row=round(r, 1), col=round(c, 1)))
        if i % 50 == 0:
            print(f"    tile {i + 1}/{len(tiles)}  ships so far: {len(rows)}  ({time.time() - t0:.0f} s)", end="\r")
    print(f"    searched {n_used} tiles with sea, {len(rows)} raw detections" + " " * 20)
    for s in srcs.values():
        s.close()
    sea_src.close()

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    geo = SceneGeo(meta)
    lon, lat = geo.pixel_to_lonlat(df["row"].values, df["col"].values)
    df["lon"], df["lat"] = np.round(lon, 6), np.round(lat, 6)
    df["time_utc"] = [t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z" for t in geo.time_at(lon, lat)]
    df["scene_id"] = meta["product_id"]
    df["method"] = method
    df = dedupe(df, radius_m=max(60.0, 3 * res))
    df = df.sort_values("confidence", ascending=False).reset_index(drop=True)
    df["detection_id"] = [f"{meta['product_id'][-4:]}_{i:04d}" for i in range(len(df))]
    for c in COLUMNS:
        if c not in df:
            df[c] = np.nan
    return df[COLUMNS + [c for c in df.columns if c not in COLUMNS]]


# Merge detections closer than radius_m, keeping the one with the highest `by`
# (the most confident one). With max_dt_s, only detections imaged within that
# many seconds of each other are merged, so two different passes over the same
# spot are both kept.
def dedupe(df: pd.DataFrame, radius_m: float = 60.0, max_dt_s: float | None = None,
           by: str = "confidence") -> pd.DataFrame:
    if len(df) < 2:
        return df
    df = df.sort_values(by, ascending=False).reset_index(drop=True)
    lat0 = np.radians(df["lat"].mean())
    x = np.radians(df["lon"].values) * 6371000 * np.cos(lat0)
    y = np.radians(df["lat"].values) * 6371000
    t = epoch_seconds(df["time_utc"]) if max_dt_s else None
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([x, y]))
    drop = np.zeros(len(df), bool)
    for i in range(len(df)):
        if drop[i]:
            continue
        for j in tree.query_ball_point([x[i], y[i]], radius_m):
            if j <= i or drop[j]:
                continue
            if max_dt_s is not None and abs(t[j] - t[i]) > max_dt_s:
                continue
            drop[j] = True
    return df[~drop].reset_index(drop=True)
