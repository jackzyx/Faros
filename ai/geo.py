"""Pixel <-> lat/lon and the exact time each pixel was imaged."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import rasterio
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator


class SceneGeo:
    def __init__(self, meta: dict):
        self.meta = meta
        self.transform = rasterio.Affine(*meta["transform"])
        self.epsg = meta["epsg"]
        self.to_ll = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        self.to_utm = Transformer.from_crs(4326, self.epsg, always_xy=True)
        g = meta["gcp"]
        pts = np.column_stack([g["lon"], g["lat"]])
        self.t0 = datetime.fromisoformat(meta["first_line_time"])
        self._time = LinearNDInterpolator(pts, g["time"])
        self._time_nn = NearestNDInterpolator(pts, g["time"])
        self._inc = LinearNDInterpolator(pts, g["incidence"])
        self._inc_nn = NearestNDInterpolator(pts, g["incidence"])
        self._rng = LinearNDInterpolator(pts, g["slant_range"])
        self._rng_nn = NearestNDInterpolator(pts, g["slant_range"])

    def pixel_to_lonlat(self, rows, cols):
        rows, cols = np.asarray(rows, float), np.asarray(cols, float)
        x, y = self.transform * (cols + 0.5, rows + 0.5)
        lon, lat = self.to_ll.transform(x, y)
        return np.asarray(lon), np.asarray(lat)

    @staticmethod
    def _interp(f, fnn, lon, lat):
        v = f(lon, lat)
        bad = ~np.isfinite(v)
        if np.any(bad):
            v[bad] = fnn(np.asarray(lon)[bad], np.asarray(lat)[bad])
        return v

    def time_at(self, lon, lat):
        """UTC time the radar imaged each position (varies ~25 s across a scene)."""
        s = self._interp(self._time, self._time_nn, np.atleast_1d(lon), np.atleast_1d(lat))
        return [self.t0 + timedelta(seconds=float(v)) for v in s]

    def incidence_at(self, lon, lat):
        return self._interp(self._inc, self._inc_nn, np.atleast_1d(lon), np.atleast_1d(lat))

    def slant_range_at(self, lon, lat):
        return self._interp(self._rng, self._rng_nn, np.atleast_1d(lon), np.atleast_1d(lat))


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(a))
