"""Cut the scene into overlapping tiles.

Tiles are 800 x 800 px (8 km at 10 m) with 100 px overlap, the tile size the
xView3 model was trained on. Each tile also has a "core": the part it owns.
A detection is kept only by the tile whose core contains it, so a ship sitting
in an overlap strip is not counted twice.

tiles.csv lists every tile and how much of it is sea. The detectors (CFAR and
the CNN) use it to read tiles straight from the scene GeoTIFFs, so tiles do not
have to be stored twice. save_tiles() writes them to disk as arrays as well,
for training your own model.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


# One tile: where it sits in the scene (top-left pixel and size) and its core.
@dataclass
class Tile:
    row: int  # top-left in scene pixels
    col: int
    h: int
    w: int
    core: tuple  # (r0, c0, r1, c1) in scene pixels, half-open

    # True if scene pixel (r, c) belongs to this tile's core.
    def owns(self, r: float, c: float) -> bool:
        r0, c0, r1, c1 = self.core
        return r0 <= r < r1 and c0 <= c < c1


# Start positions of the tiles along one side of the image (n pixels long).
# The last tile is pushed back so it ends exactly at the image edge.
def _starts(n: int, size: int, step: int) -> list:
    if n <= size:
        return [0]
    s = list(range(0, n - size, step))
    s.append(n - size)
    return sorted(set(s))


# All tiles for an image of the given size. Every pixel is in exactly one core.
def make_tiles(height: int, width: int, size: int = 800, overlap: int = 100) -> list:
    step = size - overlap
    rows, cols = _starts(height, size, step), _starts(width, size, step)
    tiles = []
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            h, w = min(size, height - r), min(size, width - c)
            # core boundaries: halfway into the overlap with each neighbour
            r0 = 0 if i == 0 else (r + (rows[i - 1] + size)) // 2
            r1 = height if i == len(rows) - 1 else (r + h + rows[i + 1]) // 2
            c0 = 0 if j == 0 else (c + (cols[j - 1] + size)) // 2
            c1 = width if j == len(cols) - 1 else (c + w + cols[j + 1]) // 2
            tiles.append(Tile(r, c, h, w, (r0, c0, r1, c1)))
    return tiles


# Write tiles.csv for a scene: one line per tile with its position, its core
# and the share of it that is sea (from sea_mask.tif). Returns the same table.
def write_tile_index(scene_dir: str, meta: dict, size: int = 800, overlap: int = 100) -> pd.DataFrame:
    rows = []
    with rasterio.open(os.path.join(scene_dir, "sea_mask.tif")) as sea:
        for i, t in enumerate(make_tiles(meta["height"], meta["width"], size, overlap)):
            frac = float(sea.read(1, window=Window(t.col, t.row, t.w, t.h)).mean())
            rows.append(dict(tile_id=i, row=t.row, col=t.col, h=t.h, w=t.w, core_r0=t.core[0], core_c0=t.core[1],
                             core_r1=t.core[2], core_c1=t.core[3], sea_frac=round(frac, 4)))
    index = pd.DataFrame(rows)
    index.to_csv(os.path.join(scene_dir, "tiles.csv"), index=False)
    print(f"    {len(index)} tiles of {size} px ({overlap} px overlap), {int((index['sea_frac'] >= 0.01).sum())} with sea")
    return index


# Optional, for training: save every tile that has sea as tiles/<tile_id>.npy,
# a float16 array of shape (3, 800, 800) holding VH dB, VV dB and seabed depth,
# the channel order the xView3 model uses. About 3.7 MB per tile.
def save_tiles(scene_dir: str, meta: dict, index: pd.DataFrame, min_sea: float = 0.01) -> str:
    out = os.path.join(scene_dir, "tiles")
    os.makedirs(out, exist_ok=True)
    srcs = [rasterio.open(os.path.join(scene_dir, meta["files"][k])) for k in ("vh", "vv", "bathymetry")
            if k in meta["files"]]
    keep = index[index["sea_frac"] >= min_sea]
    for t in keep.itertuples():
        win = Window(t.col, t.row, t.w, t.h)
        np.save(os.path.join(out, f"{t.tile_id:05d}.npy"), np.stack([s.read(1, window=win) for s in srcs]).astype(np.float16))
    for s in srcs:
        s.close()
    print(f"    saved {len(keep)} tiles -> {out}")
    return out
