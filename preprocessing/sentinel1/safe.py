"""Read a Sentinel-1 IW GRD product (.SAFE folder or the .zip you download).

A GRD product contains, per polarisation (VV and VH):
  measurement/*.tiff               the raw radar image (digital numbers, uint16)
  annotation/*.xml                 timing, geometry and a grid of lat/lon tie points
  annotation/calibration/calibration-*.xml   lookup table to turn DN into sigma0
  annotation/calibration/noise-*.xml         thermal noise to subtract

This file only reads. The maths that uses these tables is in calibrate.py.

Quick check (prints date, size and bands):
  python preprocessing\\sentinel1\\safe.py C:\\path\\to\\scene.zip
"""
from __future__ import annotations

import os
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np


# Turn a time written as text in the ESA files ("2024-11-20T17:01:59.123456")
# into a Python datetime in UTC.
def parse_time(s: str) -> datetime:
    s = s.strip()
    fmt = "%Y-%m-%dT%H:%M:%S.%f" if "." in s else "%Y-%m-%dT%H:%M:%S"
    return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)


# Turn a line of numbers separated by spaces ("1.0 2.5 3.1") into a numpy array.
# The ESA tables store their values this way.
def _floats(text: str) -> np.ndarray:
    return np.array(text.split(), dtype=np.float64)


# Opens one Sentinel-1 product and lets the rest of the code ask for files inside it.
# Works the same for a zip and for an unzipped .SAFE folder, so the 1.1 GB zips
# never have to be unpacked.
class SafeReader:
    """Gives access to files inside a .SAFE folder or a .SAFE zip, without unzipping."""

    # Open the product, list every file inside it, and work out the product name
    # (the file name without .zip / .SAFE).
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.is_zip = self.path.lower().endswith(".zip")
        if self.is_zip:
            self._zip = zipfile.ZipFile(self.path)
            self._names = self._zip.namelist()
        else:
            self._zip = None
            self._names = []
            for root, _, files in os.walk(self.path):
                for f in files:
                    rel = os.path.relpath(os.path.join(root, f), self.path)
                    self._names.append(rel.replace("\\", "/"))
        name = os.path.basename(self.path)
        name = re.sub(r"\.zip$", "", name, flags=re.I)
        name = re.sub(r"\.SAFE$", "", name, flags=re.I)
        self.product_id = name

    # Find a file inside the product by a name pattern (a regular expression).
    # Returns the first match, or None if there is none.
    def find(self, pattern: str) -> str | None:
        rx = re.compile(pattern, re.I)
        hits = [n for n in self._names if rx.search(n)]
        return sorted(hits)[0] if hits else None

    # Read one small text file (the XML files) from the product and return its text.
    def read_text(self, member: str) -> str:
        if self.is_zip:
            return self._zip.read(member).decode("utf-8")
        with open(os.path.join(self.path, member), "r", encoding="utf-8") as f:
            return f.read()

    # Give the address of the big image file in a form rasterio can open.
    # For a zip this is a "/vsizip/..." path, which reads the image straight from the zip.
    def gdal_path(self, member: str) -> str:
        """Path GDAL/rasterio can open directly (inside the zip if needed)."""
        if self.is_zip:
            return "/vsizip/" + self.path.replace("\\", "/") + "/" + member
        return os.path.join(self.path, member)


# Everything about one polarisation (VV or VH): where its image is, its size,
# and the two tables calibrate.py needs (calibration and thermal noise).
# The tables are sparse: values are given only on some lines and some pixels.
@dataclass
class PolBand:
    pol: str
    tiff: str  # GDAL path
    width: int
    height: int
    # calibration: lines (n), pixels per vector (list of arrays), sigma LUT per vector
    cal_lines: np.ndarray = None
    cal_pixels: list = None
    cal_sigma: list = None
    # noise range vectors
    nr_lines: np.ndarray = None
    nr_pixels: list = None
    nr_lut: list = None
    # noise azimuth blocks: list of dicts
    na_blocks: list = field(default_factory=list)


# Everything about one whole scene: which satellite, when it was taken, the image
# size, the bands (PolBand above), and the tie points. A tie point says "image
# pixel (line, pixel) is at this lat/lon, was recorded at this time, at this
# viewing angle". They are what lets us put the image on a map later.
@dataclass
class Scene:
    product_id: str
    mission: str
    pass_direction: str  # Ascending / Descending
    platform_heading: float  # degrees clockwise from north
    start: datetime
    stop: datetime
    first_line_time: datetime
    line_interval: float  # seconds per line
    width: int
    height: int
    pixel_spacing: float
    radar_frequency: float
    bands: dict  # pol -> PolBand
    gcp_line: np.ndarray
    gcp_pixel: np.ndarray
    gcp_lat: np.ndarray
    gcp_lon: np.ndarray
    gcp_height: np.ndarray
    gcp_time: np.ndarray  # seconds since first_line_time
    gcp_incidence: np.ndarray
    gcp_slant_range: np.ndarray  # metres
    orbit_speed: float  # m/s, mean platform speed

    # The outline of the scene on the map. Walks around the edge of the tie-point
    # grid (top, right, bottom, left) and returns the corners as (lon, lat) pairs.
    def footprint_lonlat(self) -> list:
        """Outline of the image from the tie-point grid (lon, lat pairs, closed ring)."""
        lines = np.unique(self.gcp_line)
        pix = np.unique(self.gcp_pixel)
        ring = []
        # The (lon, lat) of the tie point at image position (line l, pixel p).
        def pt(l, p):
            i = np.where((self.gcp_line == l) & (self.gcp_pixel == p))[0]
            return (float(self.gcp_lon[i[0]]), float(self.gcp_lat[i[0]])) if len(i) else None
        for p in pix:
            ring.append(pt(lines[0], p))
        for l in lines[1:]:
            ring.append(pt(l, pix[-1]))
        for p in pix[::-1][1:]:
            ring.append(pt(lines[-1], p))
        for l in lines[::-1][1:]:
            ring.append(pt(l, pix[0]))
        ring = [r for r in ring if r is not None]
        ring.append(ring[0])
        return ring


# Pull one table out of an XML file. Each entry ("vector") is one image line with
# a list of pixel positions and a value at each. Returns the lines, the pixel
# positions and the values. Used for both the calibration and the noise tables.
def _vectors(root, tag, lut_tag):
    lines, pixels, luts = [], [], []
    for v in root.iter(tag):
        lines.append(int(v.find("line").text))
        pixels.append(_floats(v.find("pixel").text))
        luts.append(_floats(v.find(lut_tag).text))
    return np.array(lines), pixels, luts


# The main function of this file: give it a scene zip, get back a filled Scene.
# For each band (VV, VH) it finds the four files (image, annotation, calibration,
# noise) and reads the tables. Then it reads the tie points, the times and the
# satellite speed from the annotation. It does not read the image pixels.
def load_scene(path: str, pols=("vv", "vh")) -> Scene:
    sr = SafeReader(path)
    bands = {}
    meta = None
    for pol in pols:
        ann = sr.find(rf"annotation/s1.*-grd-{pol}-.*\.xml$") or sr.find(rf"annotation/[^/]*{pol}[^/]*\.xml$")
        cal = sr.find(rf"annotation/calibration/calibration-.*{pol}.*\.xml$")
        noi = sr.find(rf"annotation/calibration/noise-.*{pol}.*\.xml$")
        tif = sr.find(rf"measurement/.*{pol}.*\.tiff?$")
        if not (ann and cal and tif):
            if pol == pols[0]:
                raise FileNotFoundError(f"Could not find {pol.upper()} files inside {path}")
            print(f"  note: no {pol.upper()} band in this product, skipping it")
            continue
        aroot = ET.fromstring(sr.read_text(ann))
        width = int(aroot.findtext(".//imageInformation/numberOfSamples"))
        height = int(aroot.findtext(".//imageInformation/numberOfLines"))
        b = PolBand(pol=pol, tiff=sr.gdal_path(tif), width=width, height=height)

        croot = ET.fromstring(sr.read_text(cal))
        b.cal_lines, b.cal_pixels, b.cal_sigma = _vectors(croot, "calibrationVector", "sigmaNought")

        if noi:
            nroot = ET.fromstring(sr.read_text(noi))
            if nroot.find(".//noiseRangeVector") is not None:  # IPF >= 2.9
                b.nr_lines, b.nr_pixels, b.nr_lut = _vectors(nroot, "noiseRangeVector", "noiseRangeLut")
                for v in nroot.iter("noiseAzimuthVector"):
                    b.na_blocks.append(dict(
                        l0=int(v.findtext("firstAzimuthLine")), l1=int(v.findtext("lastAzimuthLine")),
                        p0=int(v.findtext("firstRangeSample")), p1=int(v.findtext("lastRangeSample")),
                        lines=_floats(v.findtext("line")), lut=_floats(v.findtext("noiseAzimuthLut")),
                    ))
            else:  # older products
                b.nr_lines, b.nr_pixels, b.nr_lut = _vectors(nroot, "noiseVector", "noiseLut")
        bands[pol] = b

        if meta is None:
            meta = aroot

    a = meta
    pts = list(a.iter("geolocationGridPoint"))
    first_line_time = parse_time(a.findtext(".//imageInformation/productFirstLineUtcTime"))
    g = lambda t: np.array([float(p.findtext(t)) for p in pts])
    gt = np.array([(parse_time(p.findtext("azimuthTime")) - first_line_time).total_seconds() for p in pts])

    vel = []
    for o in a.iter("orbit"):
        v = o.find("velocity")
        vel.append(np.linalg.norm([float(v.findtext(k)) for k in "xyz"]))
    any_band = next(iter(bands.values()))
    return Scene(
        product_id=sr.product_id,
        mission=a.findtext(".//adsHeader/missionId") or sr.product_id[:3],
        pass_direction=a.findtext(".//productInformation/pass") or "",
        platform_heading=float(a.findtext(".//productInformation/platformHeading")),
        start=parse_time(a.findtext(".//adsHeader/startTime")),
        stop=parse_time(a.findtext(".//adsHeader/stopTime")),
        first_line_time=first_line_time,
        line_interval=float(a.findtext(".//imageInformation/azimuthTimeInterval")),
        width=any_band.width,
        height=any_band.height,
        pixel_spacing=float(a.findtext(".//imageInformation/rangePixelSpacing")),
        radar_frequency=float(a.findtext(".//productInformation/radarFrequency")),
        bands=bands,
        gcp_line=g("line"), gcp_pixel=g("pixel"), gcp_lat=g("latitude"), gcp_lon=g("longitude"),
        gcp_height=g("height"), gcp_time=gt, gcp_incidence=g("incidenceAngle"),
        gcp_slant_range=g("slantRangeTime") * 299792458.0 / 2.0,
        orbit_speed=float(np.mean(vel)) if vel else 7600.0,
    )


# Quick check: run this file on a scene zip to print what was read.
if __name__ == "__main__":
    import sys
    s = load_scene(sys.argv[1])
    print(s.product_id)
    print(f"{s.mission} {s.pass_direction}, {s.start:%Y-%m-%d %H:%M:%S} to {s.stop:%H:%M:%S} UTC")
    print(f"{s.width} x {s.height} px, bands: {', '.join(p.upper() for p in s.bands)}, {len(s.gcp_lat)} tie points")
    print(f"lat {s.gcp_lat.min():.2f} to {s.gcp_lat.max():.2f}, lon {s.gcp_lon.min():.2f} to {s.gcp_lon.max():.2f}")
