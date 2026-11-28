"""Preprocess Sentinel-1 scenes: one command from a raw scene zip to files the
detectors (CFAR and the xView3 CNN) can read.

Run it from the repo folder:

  # one scene
  python -m preprocessing.sentinel1.run --safe dataset\\sar\\20241115-20241119\\<scene>.SAFE.zip --out C:\\Users\\miste\\s1_out

  # every scene zip in a folder
  python -m preprocessing.sentinel1.run --safe dataset\\sar\\20241115-20241119 --out C:\\Users\\miste\\s1_out

We only work inside the Danish EEZ (dataset\\eez\\denmark_eez.geojson). Only the
part of a scene inside it is processed, the sea mask treats everything outside
it like land, and a scene that does not touch it is skipped.

Options:
  --method snap     calibrate with ESA SNAP (default; the CNN was trained on SNAP images)
  --method python   calibrate in pure Python (no SNAP needed)
  --area file.geojson   work inside another area instead of the Danish EEZ
  --bbox 10.4,56.0,12.9,57.8   only this lon/lat box (much faster; this one is the Kattegat)
  --save-tiles      also save every sea tile as an array, for training (about 3 GB more per full scene)

What you get, in <out>\\<scene name>\\ :
  VV_dB.tif, VH_dB.tif   calibrated, noise-cleaned radar image, 10 m UTM, in dB
  bathymetry.tif         seabed depth on the same grid (the CNN's third channel)
  sea_mask.tif           1 = sea the detectors search, 0 = land / coast strip / no data / outside the area
  tiles.csv              the 800 px tiles (100 px overlap) and how much of each is sea
  quicklook.png          a small picture to check by eye
  scene_meta.json        times, grid and tie points; written last, so it marks a finished scene
The file names and the no-data value (-32768) follow the xView3 dataset, so a
folder of these scenes can be given to the xView3 code for testing or retraining.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import rasterio

from . import calibrate, snap
from .landmask import area_box, build_sea_mask, write_bathymetry
from .quicklook import quicklook
from .safe import load_scene
from .tiles import save_tiles, write_tile_index

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# The team dataset folder: data\dataset if it exists, else dataset, in the repo.
def default_dataset() -> str:
    for p in (os.path.join(REPO, "data", "dataset"), os.path.join(REPO, "dataset")):
        if os.path.isdir(p):
            return p
    return os.path.join(REPO, "data", "dataset")


# Turn "lon_min,lat_min,lon_max,lat_max" into four numbers (or None).
def parse_bbox(s: str | None):
    if not s:
        return None
    v = [float(x) for x in s.replace(" ", "").split(",")]
    if len(v) != 4:
        raise SystemExit("--bbox needs 4 numbers: lon_min,lat_min,lon_max,lat_max")
    return tuple(v)


# All the steps for one scene. Returns the scene's meta (also saved as
# scene_meta.json), or None if the scene lies outside the work area. A scene
# that is already done is skipped unless redo is set. `area` is a polygon file
# (the Danish EEZ); None means the whole scene.
def preprocess_scene(safe: str, out_root: str, dataset: str, method: str = "snap", resolution: float = 10.0,
                     bbox=None, coast_buffer: float = 500.0, tiles_to_disk: bool = False, redo: bool = False,
                     area: str | None = None) -> dict | None:
    t0 = time.time()
    scene = load_scene(safe)
    sd = os.path.join(out_root, scene.product_id)
    meta_path = os.path.join(sd, "scene_meta.json")
    if os.path.exists(meta_path) and not redo:
        print("    already preprocessed, skipping (use --redo to do it again)")
        with open(meta_path) as f:
            return json.load(f)
    print(f"    {scene.mission} {scene.pass_direction} pass, {scene.start:%Y-%m-%d %H:%M:%S} UTC, "
          f"{scene.width}x{scene.height} px, bands: {', '.join(p.upper() for p in scene.bands)}")
    if area:  # keep only the part of the scene inside the work area
        bbox = area_box(scene.footprint_lonlat(), area, bbox)
        if bbox is None:
            print(f"    outside {os.path.basename(area)}, skipped")
            return None

    print(f"[1/4] Calibrating and placing on the map ({method})")
    if method == "snap":
        files = snap.calibrate(scene, safe, sd, resolution, bbox)
    else:
        files = calibrate.calibrate(scene, sd, resolution, bbox)
    with rasterio.open(os.path.join(sd, files["vv"])) as src:  # the grid, read back from the image itself
        epsg, transform, width, height = src.crs.to_epsg(), src.transform, src.width, src.height
    meta = dict(
        product_id=scene.product_id, mission=scene.mission, pass_direction=scene.pass_direction,
        platform_heading=scene.platform_heading, start=scene.start.isoformat(), stop=scene.stop.isoformat(),
        first_line_time=scene.first_line_time.isoformat(), orbit_speed=scene.orbit_speed,
        radar_frequency=scene.radar_frequency, method=method, epsg=epsg, resolution=resolution,
        transform=list(transform)[:6], width=width, height=height, bbox=bbox,
        area=os.path.basename(area) if area else None,
        footprint_lonlat=scene.footprint_lonlat(),
        gcp=dict(lat=scene.gcp_lat.tolist(), lon=scene.gcp_lon.tolist(), time=scene.gcp_time.tolist(),
                 incidence=scene.gcp_incidence.tolist(), slant_range=scene.gcp_slant_range.tolist()),
        files=files,
    )

    print("[2/4] Seabed depth and sea mask")
    bathy = sorted(glob.glob(os.path.join(dataset, "bathymetry", "*.tif")))
    depth = write_bathymetry(sd, meta, bathy[0] if bathy else None)
    if depth:
        meta["files"]["bathymetry"] = depth
    build_sea_mask(sd, meta, os.path.join(dataset, "coastline", "ne_10m_land.shp"), coast_buffer, area)

    print("[3/4] Tiles")
    index = write_tile_index(sd, meta)
    if tiles_to_disk:
        save_tiles(sd, meta, index)

    print("[4/4] Quicklook picture")
    quicklook(sd, meta)

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"    done in {time.time() - t0:.0f} s -> {sd}")
    return meta


# Command line: one scene, or every .zip / .SAFE in a folder. A scene that
# fails is reported and the rest still run.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--safe", required=True, help="a scene .zip / .SAFE, or a folder holding several")
    ap.add_argument("--out", required=True, help="output folder (one subfolder per scene); keep it outside git")
    ap.add_argument("--method", choices=["snap", "python"], default="snap", help="how to calibrate (snap)")
    ap.add_argument("--dataset", default=default_dataset(), help="the team dataset folder (coastline, bathymetry, eez)")
    ap.add_argument("--area", help="polygon file of the area to work in (default: the Danish EEZ in the dataset)")
    ap.add_argument("--bbox", help="only process lon_min,lat_min,lon_max,lat_max, e.g. 10.4,56.0,12.9,57.8")
    ap.add_argument("--res", type=float, default=10.0, help="pixel size in metres (10)")
    ap.add_argument("--coast-buffer", type=float, default=500.0, help="metres of sea next to land to ignore (500)")
    ap.add_argument("--save-tiles", action="store_true", help="also save sea tiles as arrays, for training")
    ap.add_argument("--redo", action="store_true", help="redo scenes that are already done")
    args = ap.parse_args()

    if os.path.isdir(args.safe) and not args.safe.upper().rstrip("/\\").endswith(".SAFE"):
        safes = sorted(glob.glob(os.path.join(args.safe, "*.zip")) + glob.glob(os.path.join(args.safe, "*.SAFE")))
    else:
        safes = [args.safe]
    if not safes:
        raise SystemExit(f"No .zip or .SAFE found in {args.safe}")
    bbox = parse_bbox(args.bbox)
    area = args.area or os.path.join(args.dataset, "eez", "denmark_eez.geojson")
    if not os.path.exists(area):
        print(f"WARNING: area file not found ({area}), working on whole scenes")
        area = None

    failed = []
    for k, safe in enumerate(safes, 1):
        print(f"\n=== Scene {k}/{len(safes)}: {os.path.basename(safe)}")
        try:
            preprocess_scene(safe, args.out, args.dataset, args.method, args.res, bbox,
                             args.coast_buffer, args.save_tiles, args.redo, area)
        except Exception as e:
            print(f"    FAILED: {e}")
            failed.append(os.path.basename(safe))
    if failed:
        raise SystemExit(f"\n{len(failed)} of {len(safes)} scenes failed:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
