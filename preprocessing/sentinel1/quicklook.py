"""A small PNG picture of a preprocessed scene, to check it by eye.

The radar image (VV) is shown in grey. Everything the sea mask excludes (land
and the coastal strip) is tinted, so a wrong mask is easy to spot. Positions
can be drawn on top as circles; the detection step uses that for its results.
"""
from __future__ import annotations

import os

import numpy as np
import rasterio
from rasterio.enums import Resampling

COLORS = {"matched": "#2ca02c", "dark": "#d62728", "infrastructure": "#ffbf00"}


# Draw the scene into quicklook.png (or out_png). `points` is an optional table
# with lat and lon columns; with a `status` column, each status gets a colour.
def quicklook(scene_dir: str, meta: dict, out_png: str | None = None, points=None, max_px: int = 2500,
              title: str = "") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pyproj import Transformer

    out_png = out_png or os.path.join(scene_dir, "quicklook.png")
    with rasterio.open(os.path.join(scene_dir, meta["files"]["vv"])) as src:
        f = max(1, int(np.ceil(max(src.width, src.height) / max_px)))  # shrink factor
        h, w = src.height // f, src.width // f
        img = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)
        tr = Transformer.from_crs(4326, src.crs, always_xy=True)
        T = src.transform
    has_data = img > -1000
    fig, ax = plt.subplots(figsize=(12, 12 * h / max(w, 1)), dpi=110)
    ax.imshow(np.where(has_data, img, np.nan), cmap="gray", vmin=-25, vmax=0)

    mask_path = os.path.join(scene_dir, "sea_mask.tif")
    if os.path.exists(mask_path):
        with rasterio.open(mask_path) as src:
            sea = src.read(1, out_shape=(h, w), resampling=Resampling.nearest).astype(bool)
        tint = np.zeros((h, w, 4), np.float32)
        tint[has_data & ~sea] = (1.0, 0.6, 0.0, 0.25)  # orange where we do not search
        ax.imshow(tint)

    if points is not None and len(points):
        x, y = tr.transform(points["lon"].values, points["lat"].values)
        col, row = ~T * (np.asarray(x), np.asarray(y))
        status = points["status"].fillna("detection") if "status" in points else None
        for st in (status.unique() if status is not None else ["position"]):
            m = (status == st).values if status is not None else np.ones(len(points), bool)
            ax.scatter(col[m] / f, row[m] / f, s=40, facecolors="none", edgecolors=COLORS.get(st, "#00bfff"),
                       linewidths=1.2, label=f"{st} ({m.sum()})")
        ax.legend(loc="upper right", fontsize=9)

    ax.set_title(title or meta["product_id"], fontsize=9)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
