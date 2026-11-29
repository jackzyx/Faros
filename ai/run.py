"""Find the ships in preprocessed scenes and match them to AIS.

Run it from the repo folder, after preprocessing:

  python -m ai.run --scenes output\\scenes

For every scene folder it:
  1. finds ships with the xView3 CNN (--method cfar runs the baseline instead),
  2. matches them to the AIS ships that were there at that moment,
  3. cuts a small radar picture of every ship.

What it adds to each scene folder:
  detections.csv        every ship found: time, position, length, score and status.
                        status is matched (with MMSI, name, type), dark,
                        infrastructure (wind turbine or platform), or duplicate
                        (a second detection of a ship that already has its match)
  dark_candidates.csv   only the dark ones
  ais_positions.csv     where each AIS ship was when the radar passed
  ais_not_detected.csv  AIS ships over 50 m that the radar did not see
  map.geojson           detections and AIS positions together, for the map
  ships\\               one picture per ship (.png for the frontend, .tif for analysis)
  detections.png        the scene with every ship circled
With --method cfar the same files get a cfar_ prefix.

At the end it merges all scenes with the AIS paths (from `python -m preprocessing.ais.run`)
into the unified ship list, output\\geoguard.sqlite (ships.py). On top of that list it builds the
reach areas (reach.py) and heatmaps (heatmap.py) of the dark ships, the flags and risk scores of
every ship (risk.py), and the folder for the frontend (export.py).

The CNN needs PyTorch, the model code and its weights. None of them are in git:
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
  git clone https://github.com/allenai/sar_vessel_detect ai\\sar_vessel_detect
  curl.exe -L -o ai\\weights\\model.pth https://ai2-prior-sarfish.s3.us-west-2.amazonaws.com/public/sarfish-models/xview3-nov20-combo8/model.pth
(without an NVIDIA GPU use .../whl/cpu in the first line; the CNN then takes about 1 s per tile)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from datetime import datetime, timedelta

from preprocessing.ais.tracks import build_ships, find_ais_files, load_ais
from preprocessing.sentinel1.crops import cut_crops
from preprocessing.sentinel1.quicklook import quicklook
from preprocessing.sentinel1.run import default_dataset

from .detect import detect_scene
from .geo import SceneGeo
from .match import footprint_from_meta, load_infrastructure, load_windfarms, match_scene, write_match_outputs
from .export import export_frontend
from .heatmap import build_heatmap
from .reach import build_reach
from .risk import build_risk
from .ships import build_ship_list

HERE = os.path.dirname(os.path.abspath(__file__))


# Detection, AIS matching and pictures for one preprocessed scene folder.
# A scene that already has its detections is skipped unless redo is set.
def process_scene(scene_dir: str, dataset: str, method: str = "cnn", model=None, redo: bool = False):
    prefix = "" if method == "cnn" else f"{method}_"
    if os.path.exists(os.path.join(scene_dir, prefix + "detections.csv")) and not redo:
        print("    already done, skipping (use --redo to do it again)")
        return
    t0 = time.time()
    with open(os.path.join(scene_dir, "scene_meta.json")) as f:
        meta = json.load(f)

    print(f"[1/3] Finding ships ({method})")
    dets = detect_scene(scene_dir, meta, method, model)

    print("[2/3] Matching to AIS")
    start, stop = datetime.fromisoformat(meta["start"]), datetime.fromisoformat(meta["stop"])
    footprint = footprint_from_meta(meta)
    x0, y0, x1, y1 = footprint.bounds
    files = find_ais_files(os.path.join(dataset, "ais_dk"), [start, stop])
    if not files:
        raise FileNotFoundError(f"no AIS file for {start:%Y-%m-%d} in {os.path.join(dataset, 'ais_dk')}")
    # pings from 35 minutes before to 35 minutes after the pass, around the scene
    ships = build_ships(load_ais(files, start - timedelta(minutes=35), stop + timedelta(minutes=35),
                                 bbox=(x0 - 0.1, y0 - 0.1, x1 + 0.1, y1 + 0.1)))
    middle = start + (stop - start) / 2
    infra = load_infrastructure(os.path.join(dataset, "gfw", "infrastructure",
                                             "gfw_infrastructure_denmark_structures.csv"), middle)
    dets, not_seen, ais = match_scene(dets, ships, footprint, middle, geo=SceneGeo(meta), meta=meta, infra=infra,
                                      sea_mask_path=os.path.join(scene_dir, "sea_mask.tif"),
                                      windfarms=load_windfarms(dataset))

    print("[3/3] Ship pictures")
    dets = cut_crops(scene_dir, meta, dets, name=prefix + "ships")
    write_match_outputs(dets, not_seen, ais, scene_dir, prefix)
    quicklook(scene_dir, meta, os.path.join(scene_dir, prefix + "detections.png"), points=dets)
    print(f"    done in {time.time() - t0:.0f} s")


# Command line: every preprocessed scene in a folder. A scene that fails is
# reported and the rest still run.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default=os.path.join("output", "scenes"), help="folder of preprocessed scenes")
    ap.add_argument("--method", choices=["cnn", "cfar"], default="cnn", help="detector (cnn)")
    ap.add_argument("--dataset", default=default_dataset(), help="the team dataset folder (AIS, infrastructure)")
    ap.add_argument("--redo", action="store_true", help="redo scenes that are already done")
    args = ap.parse_args()

    scenes = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.scenes, "*", "scene_meta.json")))
    if not scenes:
        raise SystemExit(f"No preprocessed scenes in {args.scenes}")
    model = None
    if args.method == "cnn":
        from .xview3 import XView3Detector
        model = XView3Detector(os.path.join(HERE, "sar_vessel_detect"), os.path.join(HERE, "weights", "model.pth"))

    failed = []
    for k, sd in enumerate(scenes, 1):
        print(f"\n=== Scene {k}/{len(scenes)}: {os.path.basename(sd)}")
        try:
            process_scene(sd, args.dataset, args.method, model, args.redo)
        except Exception as e:
            print(f"    FAILED: {e}")
            failed.append(os.path.basename(sd))

    if args.method == "cnn":
        print("\n=== Ship list")
        output = os.path.dirname(os.path.abspath(args.scenes))
        if build_ship_list(output, args.dataset):
            build_reach(output, args.dataset)    # the sea each dark ship could reach in 5 and 10 hours (reach.py)
            build_heatmap(output, args.dataset)  # where a dark or silent ship most likely is, hour by hour (heatmap.py)
            build_risk(output, args.dataset)     # the flags and the risk scores of every ship (risk.py)
            export_frontend(output, args.dataset)  # everything the frontend needs, in one folder (export.py)
    if failed:
        raise SystemExit(f"\n{len(failed)} of {len(scenes)} scenes failed:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
