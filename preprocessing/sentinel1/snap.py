"""SNAP path: the same job as calibrate.py, done by ESA SNAP.

SNAP is ESA's own Sentinel-1 software. The xView3 CNN was trained on images made
with it, so this path gives the CNN the kind of image it learned from.

We start SNAP's command-line tool, gpt.exe, with the recipe in snap_graph.xml:
  orbit file -> thermal noise removal -> border noise removal -> calibration
  -> terrain correction (onto a UTM map) -> dB

SNAP's result is then copied into VV_dB.tif and VH_dB.tif on exactly the same
pixel grid calibrate.py uses, so every later step works with either path.

Needs ESA SNAP installed: https://step.esa.int/main/download/snap-download/
The first run needs internet (SNAP downloads the orbit file and a height model).
If SNAP is not in the default folder, set the SNAP_GPT environment variable to
the full path of gpt.exe.
"""
from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

from .calibrate import FLOOR_DB, NODATA, db_profile, output_grid
from .safe import Scene

GPT = os.environ.get("SNAP_GPT", r"C:\Program Files\esa-snap\bin\gpt.exe")
GRAPH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snap_graph.xml")


# The area SNAP should process, as a WKT polygon in lon/lat: the box around our
# output grid plus a small margin, so SNAP's image always covers the whole grid.
def _region_wkt(epsg: int, transform, width: int, height: int, margin: float = 0.02) -> str:
    x0, y1 = transform * (0, 0)
    x1, y0 = transform * (width, height)
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    w, s, e, n = min(lon) - margin, min(lat) - margin, max(lon) + margin, max(lat) + margin
    return f"POLYGON(({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"


# Copy one band of SNAP's result onto our grid and save it as a dB GeoTIFF.
# SNAP marks "no radar data" with exactly 0. Its noise removal can also leave
# pixels far below -50 dB; those are raised to -50 dB (see FLOOR_DB).
def _to_geotiff(img_path: str, out_path: str, epsg: int, transform, width: int, height: int):
    with rasterio.open(img_path) as src, \
            rasterio.open(out_path, "w", **db_profile(epsg, transform, width, height)) as dst:
        # where our grid starts inside SNAP's image, in whole pixels
        col0 = (transform.c - src.transform.c) / transform.a
        row0 = (src.transform.f - transform.f) / transform.a
        if abs(col0 - round(col0)) > 0.01 or abs(row0 - round(row0)) > 0.01:
            raise RuntimeError("SNAP's pixel grid does not line up with ours; check snap_graph.xml")
        col0, row0 = round(col0), round(row0)
        for r0 in range(0, height, 2048):
            n = min(2048, height - r0)
            a = src.read(1, window=Window(col0, row0 + r0, width, n), boundless=True, fill_value=0)
            empty = (a == 0) | ~np.isfinite(a)
            dst.write(np.where(empty, NODATA, np.maximum(a, FLOOR_DB)).astype(np.float32), 1,
                      window=Window(0, r0, width, n))


# The SNAP path, start to finish. Writes VV_dB.tif and VH_dB.tif into out_dir
# and returns their names, for example {"vv": "VV_dB.tif", "vh": "VH_dB.tif"}.
def calibrate(scene: Scene, safe_path: str, out_dir: str, resolution: float = 10.0, bbox=None) -> dict:
    if not os.path.exists(GPT):
        raise FileNotFoundError(f"ESA SNAP not found at {GPT}. Install SNAP, or set SNAP_GPT to the path of "
                                "gpt.exe, or use --method python.")
    os.makedirs(out_dir, exist_ok=True)
    epsg, transform, width, height = output_grid(scene, resolution, bbox)
    pols = list(scene.bands)
    tmp = os.path.join(os.path.abspath(out_dir), "_snap")  # SNAP writes _snap.dim and a _snap.data folder
    cmd = [GPT, GRAPH,
           f"-Pinput={os.path.abspath(safe_path)}",
           f"-Poutput={tmp}.dim",
           f"-Pbands={','.join('Sigma0_' + p.upper() for p in pols)}",
           f"-Pregion={_region_wkt(epsg, transform, width, height)}",
           f"-Pcrs=EPSG:{epsg}",
           f"-Presolution={resolution:g}",
           f"-Phalf_pixel={resolution / 2:g}"]
    print(f"    running ESA SNAP: EPSG:{epsg} at {resolution:g} m, {width}x{height} px")
    subprocess.run(cmd, check=True)

    files = {p: f"{p.upper()}_dB.tif" for p in pols}
    for p in pols:
        _to_geotiff(os.path.join(tmp + ".data", f"Sigma0_{p.upper()}_db.img"), os.path.join(out_dir, files[p]),
                    epsg, transform, width, height)
    os.remove(tmp + ".dim")
    shutil.rmtree(tmp + ".data")
    return files
