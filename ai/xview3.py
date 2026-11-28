"""Step 4b: the xView3 CNN (Allen Institute AI2 "sar_vessel_detect", Apache-2.0 code).

It is a Faster R-CNN (ResNet-50) trained on the xView3 Sentinel-1 dataset. It reads
three channels per 800 x 800 chip: VH dB, VV dB and bathymetry, exactly the files
our step 1 writes. It returns boxes with a score, a class (fishing / non-fishing
vessel / not a vessel) and a length estimate.

Needs (one time, see README):  pip install torch torchvision
  the repo:    git clone https://github.com/allenai/sar_vessel_detect
  the weights: model.pth (220 MB) from the link in that repo's README.
Licence note: the code is Apache-2.0, but the xView3 *training data* licence is
unverified, so treat the weights as fine for the hackathon, check before selling.
"""
from __future__ import annotations

import configparser
import os
import sys

import numpy as np

FISHING, NONFISHING, NONVESSEL = 1, 2, 3


class XView3Detector:
    def __init__(self, repo_dir: str, weights: str, score_threshold: float = 0.3, device: str | None = None):
        import torch
        src = os.path.join(repo_dir, "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        import xview3.models  # noqa: from the cloned repo

        cfg = configparser.ConfigParser()
        cfg.read(os.path.join(repo_dir, "data", "configs", "final.txt"))
        tr = cfg["training"]
        tr["Pretrained"] = "False"            # do not download ImageNet weights,
        tr["Pretrained-Backbone"] = "False"   # we load the trained ones below
        self.channels = cfg.get("data", "Channels").strip().split(",")  # vh, vv, bathymetry
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model_cls = xview3.models.models[tr.get("Model")]
        self.model = model_cls(num_classes=4, num_channels=len(self.channels), image_size=800,
                               device=self.device, config=tr)
        state = torch.load(weights, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.thr = score_threshold
        print(f"    xView3 model loaded on {self.device}, channels {self.channels}")

    def _normalise(self, vv, vh, bathy):
        layers = []
        for ch in self.channels:
            if ch in ("vv", "vh"):
                a = vv if ch == "vv" else (vh if vh is not None else vv)
                a = np.where(a < -1000, -50, a)  # no-data -> darkest value
                layers.append((np.clip(a, -50, 20) + 50) / 70)
            elif ch == "bathymetry":
                b = bathy if bathy is not None else np.full(vv.shape, -50.0, np.float32)
                b = np.where(b < -10000, -50, b)
                layers.append((np.clip(b, -6000, 2000) + 6000) / 8000)
        return np.stack(layers).astype(np.float32)

    def detect_chip(self, vv, vh, bathy, sea):
        torch = self.torch
        h, w = vv.shape
        x = self._normalise(vv, vh, bathy)
        if h < 800 or w < 800:  # pad edge chips to the training size
            x = np.pad(x, ((0, 0), (0, 800 - h), (0, 800 - w)))
        with torch.no_grad():
            out = self.model([torch.from_numpy(x).to(self.device)])[0]
        out = {k: v.cpu().numpy() for k, v in out.items()}
        dets = []
        for i, box in enumerate(out["boxes"]):
            score = float(out["scores"][i])
            if score < self.thr:
                continue
            c = float((box[0] + box[2]) / 2)
            r = float((box[1] + box[3]) / 2)
            ri, ci = int(r), int(c)
            if ri >= h or ci >= w or not sea[ri, ci]:
                continue
            label = int(out["labels"][i])
            length = float(out["lengths"][i]) if "lengths" in out else 0.0
            dets.append(dict(row=r, col=c, length_m=round(length, 1), confidence=round(score, 3),
                             is_vessel=label in (FISHING, NONFISHING), is_fishing=label == FISHING,
                             peak_db=round(float(vv[ri, ci]), 2), n_pixels=np.nan))
        return dets
