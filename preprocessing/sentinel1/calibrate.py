"""Python path: raw scene -> calibrated, noise-cleaned, map-placed image in dB.

No ESA SNAP needed. snap.py does the same job with SNAP. Both write the same
files on the same pixel grid, so every later step works with either.

What happens, in plain words:
  1. Calibration: the raw numbers (DN) become sigma0, the physical radar brightness.
  2. Thermal noise removal: the receiver's own noise is subtracted (otherwise the
     sea looks striped and too bright in VH).
  3. Geocoding: the image is moved from radar geometry (rows = time, columns =
     range) onto a north-up UTM map grid with square 10 m pixels, using the
     tie points ESA ships with every scene.
  4. dB: brightness is stored as 10*log10(sigma0), which is what the detectors expect.

SNAP also corrects for hills with a height model and uses a more precise orbit.
At sea the height is about 0 m, so for ships the difference is metres.

Output: VV_dB.tif and VH_dB.tif (float32, no-data = -32768, like the xView3 images).
"""
from __future__ import annotations

import math
import os
import warnings

import numpy as np
import rasterio
import rasterio.windows
from pyproj import Transformer
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window

from .safe import PolBand, Scene

NODATA = -32768.0  # pixels with no radar data (same value as the xView3 GeoTIFFs)
FLOOR_DB = -50.0   # darkest brightness we keep; the xView3 model clips at -50 dB too

# The raw image is in radar geometry, so rasterio warns that it has no map position. Expected.
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


# The UTM zone (as an EPSG code) that a lon/lat position falls in.
def utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


# GeoTIFF settings for a dB image. Shared with snap.py so both paths write
# files that look the same.
def db_profile(epsg: int, transform, width: int, height: int) -> dict:
    return dict(driver="GTiff", width=width, height=height, count=1, dtype="float32", crs=CRS.from_epsg(epsg),
                transform=transform, nodata=NODATA, tiled=True, blockxsize=512, blockysize=512,
                compress="deflate", predictor=3, BIGTIFF="IF_SAFER")


# The map grid the scene is written on: a north-up UTM grid that covers the
# scene (or only a lon/lat bbox), with pixel edges on whole multiples of the
# pixel size. Returns (epsg, transform, width, height). snap.py uses it too.
def output_grid(scene: Scene, resolution: float, bbox=None):
    clon, clat = float(np.mean(scene.gcp_lon)), float(np.mean(scene.gcp_lat))
    epsg = utm_epsg(clon, clat)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    x, y = tr.transform(scene.gcp_lon, scene.gcp_lat)
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    if bbox is not None:
        lon0, lat0, lon1, lat1 = bbox
        bx, by = tr.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
        xmin, xmax = max(xmin, min(bx)), min(xmax, max(bx))
        ymin, ymax = max(ymin, min(by)), min(ymax, max(by))
        if xmin >= xmax or ymin >= ymax:
            raise ValueError("The --bbox does not overlap this scene.")
    xmin = math.floor(xmin / resolution) * resolution
    ymax = math.ceil(ymax / resolution) * resolution
    width = int(math.ceil((xmax - xmin) / resolution))
    height = int(math.ceil((ymax - ymin) / resolution))
    return epsg, from_origin(xmin, ymax, resolution, resolution), width, height


# Fill in a sparse ESA table. The table has values only on some image lines and
# some pixels; this interpolates it to every pixel of the given rows.
def _lut_rows(lines_v, pixels_v, luts_v, rows: np.ndarray, width: int) -> np.ndarray:
    cols = np.arange(width, dtype=np.float64)
    dense = np.stack([np.interp(cols, p, v) for p, v in zip(pixels_v, luts_v)])  # (n_vec, width)
    lines_v = np.asarray(lines_v, dtype=np.float64)
    idx = np.clip(np.searchsorted(lines_v, rows, side="right") - 1, 0, len(lines_v) - 2)
    l0, l1 = lines_v[idx], lines_v[idx + 1]
    w = np.clip((rows - l0) / np.maximum(l1 - l0, 1e-9), 0.0, 1.0)[:, None]
    return (1 - w) * dense[idx] + w * dense[idx + 1]


# Steps 1 and 2 for a block of image rows: raw numbers -> sigma0 with the
# thermal noise removed. ESA's formula: sigma0 = (DN^2 - noise) / A^2.
def calibrate_rows(band: PolBand, dn: np.ndarray, row0: int) -> np.ndarray:
    n, w = dn.shape
    rows = np.arange(row0, row0 + n, dtype=np.float64)
    dn2 = dn.astype(np.float64) ** 2
    if band.nr_lut is not None:
        noise = _lut_rows(band.nr_lines, band.nr_pixels, band.nr_lut, rows, w)
        for blk in band.na_blocks:
            r_lo, r_hi = max(blk["l0"], row0), min(blk["l1"], row0 + n - 1)
            if r_lo > r_hi:
                continue
            az = np.interp(np.arange(r_lo, r_hi + 1), blk["lines"], blk["lut"])
            noise[r_lo - row0:r_hi - row0 + 1, blk["p0"]:blk["p1"] + 1] *= az[:, None]
        dn2 = dn2 - noise
    a = _lut_rows(band.cal_lines, band.cal_pixels, band.cal_sigma, rows, w)
    sigma0 = np.maximum(dn2 / (a ** 2), 10 ** (FLOOR_DB / 10))  # floor at -50 dB after noise subtraction
    sigma0[dn == 0] = np.nan  # no-data border
    return sigma0.astype(np.float32)


# Calibrate the whole image, block by block, into a temporary GeoTIFF that is
# still in radar geometry. The tie points are attached so it can be warped next.
def _radar_geometry_sigma0(scene: Scene, out_path: str, block_rows: int = 512) -> list:
    pols = list(scene.bands)
    gcps = [GroundControlPoint(row=float(r), col=float(c), x=float(x), y=float(y), z=float(z))
            for r, c, x, y, z in zip(scene.gcp_line, scene.gcp_pixel, scene.gcp_lon, scene.gcp_lat, scene.gcp_height)]
    profile = dict(driver="GTiff", width=scene.width, height=scene.height, count=len(pols), dtype="float32",
                   nodata=np.nan, tiled=True, blockxsize=512, blockysize=512, BIGTIFF="YES")
    srcs = {p: rasterio.open(scene.bands[p].tiff) for p in pols}
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.gcps = (gcps, CRS.from_epsg(4326))
        for row0 in range(0, scene.height, block_rows):
            n = min(block_rows, scene.height - row0)
            win = Window(0, row0, scene.width, n)
            for i, p in enumerate(pols):
                dn = srcs[p].read(1, window=win)
                dst.write(calibrate_rows(scene.bands[p], dn, row0), i + 1, window=win)
            print(f"    calibrated rows {row0 + n}/{scene.height}", end="\r")
    for s in srcs.values():
        s.close()
    print()
    return pols


# The Python path, start to finish. Writes VV_dB.tif and VH_dB.tif into out_dir
# and returns their names, for example {"vv": "VV_dB.tif", "vh": "VH_dB.tif"}.
def calibrate(scene: Scene, out_dir: str, resolution: float = 10.0, bbox=None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "_radar_geometry_sigma0.tif")
    pols = _radar_geometry_sigma0(scene, tmp)

    epsg, transform, width, height = output_grid(scene, resolution, bbox)
    print(f"    placing on the map: EPSG:{epsg} at {resolution:g} m, {width}x{height} px")
    files = {p: f"{p.upper()}_dB.tif" for p in pols}
    with rasterio.open(tmp) as src:
        gcps, gcp_crs = src.gcps
        dsts = {p: rasterio.open(os.path.join(out_dir, files[p]), "w", **db_profile(epsg, transform, width, height))
                for p in pols}
        step = 2048
        for r0 in range(0, height, step):
            for c0 in range(0, width, step):
                win = Window(c0, r0, min(step, width - c0), min(step, height - r0))
                data = np.full((len(pols), int(win.height), int(win.width)), np.nan, np.float32)
                # thin-plate-spline warp through the ESA tie points (exact at every tie point)
                reproject(rasterio.band(src, list(range(1, len(pols) + 1))), data,
                          gcps=gcps, src_crs=gcp_crs, src_nodata=np.nan,
                          dst_transform=rasterio.windows.transform(win, transform), dst_crs=CRS.from_epsg(epsg),
                          dst_nodata=np.nan, resampling=Resampling.bilinear, SRC_METHOD="GCP_TPS")
                for i, p in enumerate(pols):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        db = 10.0 * np.log10(data[i])
                    db[~np.isfinite(db)] = NODATA
                    dsts[p].write(db.astype(np.float32), 1, window=win)
            print(f"    placed rows {min(r0 + step, height)}/{height}", end="\r")
        for d in dsts.values():
            d.close()
    print()
    os.remove(tmp)
    return files
