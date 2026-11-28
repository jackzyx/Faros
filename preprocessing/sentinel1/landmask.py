"""Seabed depth and the sea mask, on the same pixel grid as the scene image.

Seabed depth (bathymetry.tif) is the CNN's third input channel, next to VH and VV.
It comes from the GEBCO grid in the dataset, stretched onto the scene grid.

The sea mask (sea_mask.tif) says where the detectors may search: 1 = open sea,
0 = land, coastal strip, no radar data, or outside the work area. Land is bright
and full of ship-like corners (buildings, harbour cranes), so we only search the
sea. Three sources:
  - the Natural Earth land polygons (dataset/coastline/ne_10m_land.shp), grown
    by a buffer (default 500 m) because 1:10m is coarse in the Danish straits;
  - GEBCO (height above 0 m = land), which catches small islands Natural Earth
    leaves out;
  - the work area (for us the Danish EEZ, dataset/eez/denmark_eez.geojson):
    everything outside it is treated exactly like land.
"""
from __future__ import annotations

import os

import rasterio
import rasterio.windows
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from shapely.geometry import Polygon, box, mapping
from shapely.ops import transform as shp_transform

from .calibrate import db_profile


# The lon/lat box around the part of a scene that lies inside the work area
# (and inside bbox, if one is given). None means the scene does not touch the
# area at all. Used to process only the part of a scene we work on.
def area_box(footprint_lonlat: list, area_path: str, bbox=None):
    import geopandas as gpd

    part = Polygon(footprint_lonlat).intersection(gpd.read_file(area_path).union_all())
    if bbox is not None:
        part = part.intersection(box(*bbox))
    return None if part.is_empty else part.bounds


# Stretch the GEBCO depth grid onto the scene grid and save it as bathymetry.tif
# (metres, negative = below sea level). Returns the file name, or None if the
# dataset has no bathymetry file.
def write_bathymetry(scene_dir: str, meta: dict, bathymetry_path: str | None) -> str | None:
    if not bathymetry_path or not os.path.exists(bathymetry_path):
        print("    WARNING: bathymetry file not found, the CNN will run without depth")
        return None
    epsg, width, height = meta["epsg"], meta["width"], meta["height"]
    transform = rasterio.Affine(*meta["transform"])
    prof = db_profile(epsg, transform, width, height)
    with rasterio.open(bathymetry_path) as src, \
            WarpedVRT(src, crs=prof["crs"], transform=transform, width=width, height=height,
                      resampling=Resampling.bilinear, nodata=prof["nodata"]) as vrt, \
            rasterio.open(os.path.join(scene_dir, "bathymetry.tif"), "w", **prof) as dst:
        for r0 in range(0, height, 2048):
            win = Window(0, r0, width, min(2048, height - r0))
            dst.write(vrt.read(1, window=win).astype("float32"), 1, window=win)
    return "bathymetry.tif"


# Write sea_mask.tif (1 = open sea we search, 0 = land / coastal strip / no data
# / outside the work area). area_path is a polygon file; None means no area limit.
def build_sea_mask(scene_dir: str, meta: dict, coastline_path: str | None, buffer_m: float = 500.0,
                   area_path: str | None = None) -> str:
    import geopandas as gpd

    epsg, width, height = meta["epsg"], meta["width"], meta["height"]
    transform = rasterio.Affine(*meta["transform"])
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True).transform
    to_ll = Transformer.from_crs(epsg, 4326, always_xy=True).transform

    # scene bounds in lon/lat, with a margin so the buffer is right at the edges
    x0, y1 = transform * (0, 0)
    x1, y0 = transform * (width, height)
    bb = shp_transform(to_ll, box(x0 - 5000, y0 - 5000, x1 + 5000, y1 + 5000)).bounds
    clip = box(*bb)

    area_shapes = []
    if area_path:
        for g in gpd.read_file(area_path, bbox=bb).geometry:
            g = g.intersection(clip)
            if not g.is_empty:
                area_shapes.append(mapping(shp_transform(to_utm, g)))

    land_shapes = []
    if coastline_path and os.path.exists(coastline_path):
        for g in gpd.read_file(coastline_path, bbox=bb).geometry:
            g = g.intersection(clip)
            if g.is_empty:
                continue
            g = shp_transform(to_utm, g)
            if buffer_m > 0:
                g = g.buffer(buffer_m)
            land_shapes.append(mapping(g))
    else:
        print("    WARNING: coastline file not found, no coastline mask applied")

    files = meta["files"]
    out = os.path.join(scene_dir, "sea_mask.tif")
    prof = dict(driver="GTiff", width=width, height=height, count=1, dtype="uint8", crs=f"EPSG:{epsg}",
                transform=transform, nodata=None, tiled=True, blockxsize=512, blockysize=512, compress="deflate")
    n_sea = 0
    with rasterio.open(os.path.join(scene_dir, files["vv"])) as src, rasterio.open(out, "w", **prof) as dst:
        depth = rasterio.open(os.path.join(scene_dir, files["bathymetry"])) if "bathymetry" in files else None
        for r0 in range(0, height, 2048):
            win = Window(0, r0, width, min(2048, height - r0))
            sea = src.read(1, window=win) > -1000  # has radar data
            if land_shapes:
                land = rasterize(land_shapes, out_shape=sea.shape, transform=rasterio.windows.transform(win, transform),
                                 fill=0, default_value=1, dtype="uint8").astype(bool)
                sea &= ~land
            if depth is not None:
                sea &= ~(depth.read(1, window=win) > 0)  # above sea level = land
            if area_path:
                inside = rasterize(area_shapes, out_shape=sea.shape, transform=rasterio.windows.transform(win, transform),
                                   fill=0, default_value=1, dtype="uint8").astype(bool) if area_shapes else False
                sea &= inside
            n_sea += int(sea.sum())
            dst.write(sea.astype("uint8"), 1, window=win)
        if depth is not None:
            depth.close()
    where = f", inside {os.path.basename(area_path)}" if area_path else ""
    print(f"    sea area to search: {n_sea * meta['resolution'] ** 2 / 1e6:,.0f} km2 (coast buffer {buffer_m:g} m{where})")
    return out
