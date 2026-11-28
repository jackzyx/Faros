"""Cut a small picture around each ship position.

This needs positions, so it runs after detection, or with any other list of
positions (AIS, Global Fishing Watch). The picture is cut from the full scene,
centred on the position, never from a tile, so a ship on a tile border is whole.

Written into <scene folder>/<name>/ for every position:
  <id>.tif   2-band GeoTIFF (VV dB, VH dB), for analysis or training
  <id>.png   the picture for the frontend: the sea dark blue and the ship
             bright, zoomed to about 2.5 ship lengths

A radar pixel is 10 m, so the picture shows the ship's shape, size and heading,
not details like a photo would. Radar has no real colour: the blue is only for
display, so label the picture as a radar image.

The detection step (ai.run) calls this for every ship it finds.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
from pyproj import Transformer
from rasterio.windows import Window


SEA, SHIP = np.array([8, 28, 58]), np.array([255, 250, 235])  # display colours (red, green, blue)


# Scale a dB image to 0..1 for a picture: the sea around the ship (the median)
# becomes dark and anything 22 dB brighter becomes white. No-data counts as sea.
def _bright(db: np.ndarray) -> np.ndarray:
    ok = db > -1000
    lo = np.median(db[ok]) + 2 if ok.any() else 0.0
    return np.clip((np.where(ok, db, lo) - lo) / 22, 0, 1)


# Cut one crop per row of `points` and return the table with the crop files
# added. The crop is at least min_px wide, or 3 ship lengths if length_m is
# known. Positions outside the scene are dropped.
def cut_crops(scene_dir: str, meta: dict, points: pd.DataFrame, name: str = "crops", min_px: int = 96,
              png_px: int = 512) -> pd.DataFrame:
    from PIL import Image

    out_dir = os.path.join(scene_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    res = meta["resolution"]
    pts = points.reset_index(drop=True).copy()
    # lat/lon -> pixel position in this scene (any row/col already in the table may be from another grid)
    x, y = Transformer.from_crs(4326, meta["epsg"], always_xy=True).transform(pts["lon"].values, pts["lat"].values)
    col, row = ~rasterio.Affine(*meta["transform"]) * (np.asarray(x), np.asarray(y))
    pts["row"], pts["col"] = np.round(row - 0.5, 1), np.round(col - 0.5, 1)
    if "detection_id" not in pts:
        pts["detection_id"] = [f"{i:05d}" for i in range(len(pts))]
    pts = pts[pts["row"].between(0, meta["height"] - 1) & pts["col"].between(0, meta["width"] - 1)].reset_index(drop=True)

    vv = rasterio.open(os.path.join(scene_dir, meta["files"]["vv"]))
    vh = rasterio.open(os.path.join(scene_dir, meta["files"]["vh"])) if "vh" in meta["files"] else None
    sizes = []
    for r in pts.itertuples():
        length = getattr(r, "length_m", np.nan)
        size = int(max(min_px, 3 * length / res)) if np.isfinite(length) else min_px
        size += size % 2
        win = Window(int(round(r.col)) - size // 2, int(round(r.row)) - size // 2, size, size)
        a = vv.read(1, window=win, boundless=True, fill_value=-32768)
        b = vh.read(1, window=win, boundless=True, fill_value=-32768) if vh is not None else a
        # the picture: the middle of the cut (about 2.5 ship lengths, at least 400 m), smoothly enlarged
        half = int(max(20, 1.25 * length / res)) if np.isfinite(length) else 20
        mid = slice(size // 2 - half, size // 2 + half)
        grey = np.maximum(_bright(a[mid, mid]), _bright(b[mid, mid])) ** 0.8
        rgb = SEA + (SHIP - SEA) * grey[..., None]  # dark blue sea, warm white ship
        Image.fromarray(rgb.astype(np.uint8)).resize((png_px, png_px), Image.BICUBIC).save(
            os.path.join(out_dir, f"{r.detection_id}.png"))
        with rasterio.open(os.path.join(out_dir, f"{r.detection_id}.tif"), "w", driver="GTiff", width=size,
                           height=size, count=2, dtype="float32", crs=vv.crs, nodata=-32768, compress="deflate",
                           transform=rasterio.windows.transform(win, vv.transform)) as dst:
            dst.write(np.stack([a, b]).astype(np.float32))
        sizes.append(size)
    vv.close()
    if vh is not None:
        vh.close()
    pts["crop_px"] = sizes
    pts["crop_tif"] = [f"{name}/{i}.tif" for i in pts["detection_id"]]
    pts["crop_png"] = [f"{name}/{i}.png" for i in pts["detection_id"]]
    print(f"    {len(pts)} pictures -> {out_dir}")
    return pts
