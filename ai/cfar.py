"""Step 4a: CFAR ship detector (no machine learning, works out of the box).

CFAR = "constant false alarm rate". For every pixel we look at a ring of sea
around it (the "background window", leaving a "guard" gap so the ship itself is
not counted). A pixel is a ship candidate if it is much brighter than that ring:

    pixel_dB > mean_dB(ring) + k * std_dB(ring)   and   pixel_dB - mean_dB(ring) > min_contrast_dB

Candidate pixels that touch are grouped into one object. We keep objects with a
few pixels, and measure their centre, length and brightness.

Ships are metal and much brighter than water, especially in VH (cross-pol),
where the sea is very dark. We search both VV and VH and merge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class CfarParams:
    background: int = 81       # outer window size, px (810 m at 10 m)
    guard: int = 31            # inner gap left out of the background, px
    k_vv: float = 7.0          # threshold in standard deviations (VV)
    k_vh: float = 7.0          # threshold in standard deviations (VH)
    min_contrast_db: float = 8.0   # pixel must also be this many dB above the sea
    min_pixels: int = 3        # smallest object kept (3 px = 300 m2 at 10 m)
    max_length_m: float = 600.0    # bigger objects are not ships (islands, oil rigs groups)
    min_valid_frac: float = 0.5    # need at least this share of sea pixels in the ring
    merge_m: float = 60.0      # objects closer than this are merged into one


def _box_sum(a: np.ndarray, size: int) -> np.ndarray:
    return ndimage.uniform_filter(a, size=size, mode="constant", cval=0.0) * (size * size)


def cfar_map(db: np.ndarray, valid: np.ndarray, p: CfarParams, k: float):
    """Return (candidate mask, z-score, background mean) for one band."""
    x = np.where(valid, db, 0.0).astype(np.float64)
    m = valid.astype(np.float64)
    n = _box_sum(m, p.background) - _box_sum(m, p.guard)
    s1 = _box_sum(x, p.background) - _box_sum(x, p.guard)
    s2 = _box_sum(x * x, p.background) - _box_sum(x * x, p.guard)
    ring_total = p.background ** 2 - p.guard ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        std = np.sqrt(np.maximum(s2 / n - mean * mean, 1e-6))
        z = (db - mean) / std
    ok = valid & (n >= p.min_valid_frac * ring_total)
    cand = ok & (z > k) & ((db - mean) > p.min_contrast_db)
    return cand, np.where(ok, z, 0.0), np.where(ok, mean, np.nan)


def detect_chip(vv: np.ndarray, vh: np.ndarray | None, sea: np.ndarray, res: float, p: CfarParams):
    """Detect objects in one chip. Returns list of dicts in chip pixel coordinates."""
    nod = -1000.0
    valid = sea & (vv > nod)
    if valid.sum() < 1000:
        return []
    cand, z_all, mean_vv = cfar_map(vv, valid, p, p.k_vv)
    z_vh = None
    if vh is not None:
        valid_h = valid & (vh > nod)
        cand_h, z_vh, _ = cfar_map(vh, valid_h, p, p.k_vh)
        cand = cand | cand_h
    if not cand.any():
        return []
    # small closing so a ship split by speckle stays one object
    cand = ndimage.binary_closing(cand, structure=np.ones((3, 3)), iterations=1) & valid
    lab, n = ndimage.label(cand, structure=np.ones((3, 3)))
    if n == 0:
        return []
    out = []
    objs = ndimage.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        m = lab[sl] == i
        npx = int(m.sum())
        if npx < p.min_pixels:
            continue
        rr, cc = np.nonzero(m)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        lin = 10 ** (vv[rr, cc] / 10.0)
        w = lin / lin.sum()
        r_c, c_c = float((rr * w).sum()), float((cc * w).sum())
        # length: longest axis of the pixel cloud (uniform bar of length L has variance L^2/12)
        if npx >= 2:
            cov = np.cov(np.vstack([rr, cc]).astype(float))
            lam = float(np.max(np.linalg.eigvalsh(cov))) if np.ndim(cov) == 2 else 0.0
            length = (np.sqrt(12 * max(lam, 0.0)) + 1.0) * res
        else:
            length = res
        if length > p.max_length_m:
            continue
        zmax = float(z_all[rr, cc].max())
        if z_vh is not None:
            zmax = max(zmax, float(z_vh[rr, cc].max()))
        peak = float(vv[rr, cc].max())
        bg = float(np.nanmedian(mean_vv[rr, cc]))
        # heuristic confidence: 0.5 at the threshold, ~0.95 at 3 std above it, more pixels helps
        conf = 1.0 / (1.0 + np.exp(-(zmax - p.k_vv) / 1.0 - 0.15 * (npx - p.min_pixels)))
        out.append(dict(row=r_c, col=c_c, length_m=round(length, 1), n_pixels=npx, peak_db=round(peak, 2),
                        background_db=round(bg, 2), z=round(zmax, 2), confidence=round(float(conf), 3)))
    return _merge_close(out, p.merge_m / res)


def _merge_close(dets, radius_px):
    if len(dets) < 2:
        return dets
    pts = np.array([[d["row"], d["col"]] for d in dets])
    order = np.argsort([-d["confidence"] for d in dets])
    used = np.zeros(len(dets), bool)
    keep = []
    for i in order:
        if used[i]:
            continue
        dist = np.hypot(*(pts - pts[i]).T)
        grp = np.where((dist <= radius_px) & ~used)[0]
        used[grp] = True
        d = dict(dets[i])
        d["n_pixels"] = int(sum(dets[j]["n_pixels"] for j in grp))
        d["length_m"] = max(dets[j]["length_m"] for j in grp)
        keep.append(d)
    return keep
