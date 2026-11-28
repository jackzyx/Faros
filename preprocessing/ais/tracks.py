"""AIS loading (Danish Maritime Authority daily files) and per-ship tracks.

Each ship becomes a `Ship` object holding its track (time, lat, lon, speed,
course) and static info (name, type, length). `Ship.position_at(t)` estimates
where the ship was at the exact radar time:
  - between two pings: straight-line interpolation;
  - a little after the last ping (or before the first): dead reckoning from
    speed and course, up to `max_extrapolate_s`.
"""
from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

DMA_COLS = {"# Timestamp": "time", "Timestamp": "time", "Type of mobile": "mobile_type", "MMSI": "mmsi",
            "Latitude": "lat", "Longitude": "lon", "Navigational status": "nav_status", "SOG": "sog",
            "COG": "cog", "Heading": "heading", "IMO": "imo", "Callsign": "callsign", "Name": "name",
            "Ship type": "ship_type", "Length": "length", "Width": "width", "Draught": "draught",
            "Destination": "destination"}
USE = list(DMA_COLS)


def _open_csv(path: str):
    if path.lower().endswith(".zip"):
        z = zipfile.ZipFile(path)
        member = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        return z.open(member)
    return open(path, "rb")


def load_ais(paths, t_start: datetime, t_end: datetime, bbox=None, chunksize: int = 1_000_000) -> pd.DataFrame:
    """Read DMA AIS CSV(s) or zip(s), keep only pings in [t_start, t_end] and the bbox."""
    parts = []
    for path in paths:
        print(f"    reading AIS {os.path.basename(path)} ...")
        with _open_csv(path) as fh:
            reader = pd.read_csv(fh, chunksize=chunksize, dtype=str, usecols=lambda c: c in DMA_COLS,
                                 on_bad_lines="skip")
            for c in reader:
                c = c.rename(columns=DMA_COLS)
                # quick text filter on the hour before parsing dates (fast)
                t = pd.to_datetime(c["time"], format="%d/%m/%Y %H:%M:%S", errors="coerce", utc=True)
                keep = (t >= pd.Timestamp(t_start)) & (t <= pd.Timestamp(t_end))
                if not keep.any():
                    continue
                c = c[keep].copy()
                c["time"] = t[keep]
                for k in ("lat", "lon", "sog", "cog", "heading", "length", "width", "draught"):
                    if k in c:
                        c[k] = pd.to_numeric(c[k].str.replace(",", ".", regex=False), errors="coerce")
                if bbox is not None:
                    lon0, lat0, lon1, lat1 = bbox
                    c = c[c["lat"].between(lat0, lat1) & c["lon"].between(lon0, lon1)]
                parts.append(c)
    if not parts:
        return pd.DataFrame(columns=list(DMA_COLS.values()))
    df = pd.concat(parts, ignore_index=True)
    df["mmsi"] = pd.to_numeric(df["mmsi"], errors="coerce")
    # ships only: 9-digit MMSI starting 2-7, class A/B; drop base stations, aids to navigation, aircraft
    df = df[df["mmsi"].between(200_000_000, 799_999_999)]
    if "mobile_type" in df:
        df = df[df["mobile_type"].isin(["Class A", "Class B"])]
    df = df[df["lat"].between(-90, 90) & df["lon"].between(-180, 180)]
    df = df.drop_duplicates(["mmsi", "time"]).sort_values(["mmsi", "time"])
    df["mmsi"] = df["mmsi"].astype("int64")
    print(f"    {len(df):,} AIS pings from {df['mmsi'].nunique():,} ships in the time window")
    return df


def epoch_seconds(times) -> np.ndarray:
    """UTC times -> float seconds since 1970 (independent of pandas' internal time unit)."""
    t = pd.to_datetime(pd.Series(times), utc=True)
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).values.astype(float)


def _mode(s: pd.Series):
    s = s.dropna()
    s = s[~s.astype(str).isin(["", "Unknown", "Undefined", "nan"])]
    return s.mode().iloc[0] if len(s) else None


@dataclass
class Ship:
    mmsi: int
    name: str | None
    ship_type: str | None
    length: float | None
    imo: str | None
    t: np.ndarray = field(repr=False)     # seconds since epoch
    lat: np.ndarray = field(repr=False)
    lon: np.ndarray = field(repr=False)
    sog: np.ndarray = field(repr=False)   # knots
    cog: np.ndarray = field(repr=False)   # degrees

    def position_at(self, when: datetime, max_gap_s: float = 1800, max_extrapolate_s: float = 600):
        """Estimated (lat, lon, sog_knots, cog_deg, age_s) at `when`, or None if too uncertain.
        age_s = seconds to the nearest real ping (how much we guessed)."""
        ts = when.timestamp()
        t = self.t
        i = np.searchsorted(t, ts)
        if 0 < i < len(t):
            t0, t1 = t[i - 1], t[i]
            if t1 - t0 <= max_gap_s:
                w = (ts - t0) / max(t1 - t0, 1e-6)
                lat = self.lat[i - 1] + w * (self.lat[i] - self.lat[i - 1])
                dlon = ((self.lon[i] - self.lon[i - 1] + 180) % 360) - 180
                lon = self.lon[i - 1] + w * dlon
                # velocity from the two pings (more reliable than reported SOG/COG)
                dt = max(t1 - t0, 1e-6)
                vn = (self.lat[i] - self.lat[i - 1]) * 111_320 / dt
                ve = dlon * 111_320 * np.cos(np.radians(lat)) / dt
                sog = np.hypot(vn, ve) / 0.514444
                cog = (np.degrees(np.arctan2(ve, vn)) + 360) % 360
                return lat, lon, sog, cog, min(ts - t0, t1 - ts)
        # outside the track: dead reckoning from the nearest ping
        j = 0 if i == 0 else len(t) - 1
        dt = ts - t[j]
        if abs(dt) > max_extrapolate_s:
            return None
        sog = self.sog[j] if np.isfinite(self.sog[j]) else 0.0
        cog = self.cog[j] if np.isfinite(self.cog[j]) else 0.0
        if sog > 102:  # 102.3 = "not available"
            sog = 0.0
        d = sog * 0.514444 * dt
        lat = self.lat[j] + d * np.cos(np.radians(cog)) / 111_320
        lon = self.lon[j] + d * np.sin(np.radians(cog)) / (111_320 * np.cos(np.radians(self.lat[j])))
        return lat, lon, sog, cog, abs(dt)


def build_ships(df: pd.DataFrame) -> dict:
    ships = {}
    for mmsi, g in df.groupby("mmsi", sort=False):
        length = g["length"].dropna() if "length" in g else pd.Series(dtype=float)
        length = length[length > 0]
        ships[int(mmsi)] = Ship(
            mmsi=int(mmsi), name=_mode(g["name"]) if "name" in g else None,
            ship_type=_mode(g["ship_type"]) if "ship_type" in g else None,
            length=float(length.median()) if len(length) else None,
            imo=_mode(g["imo"]) if "imo" in g else None,
            t=epoch_seconds(g["time"]),
            lat=g["lat"].values.astype(float), lon=g["lon"].values.astype(float),
            sog=g["sog"].values.astype(float) if "sog" in g else np.full(len(g), np.nan),
            cog=g["cog"].values.astype(float) if "cog" in g else np.full(len(g), np.nan),
        )
    return ships


def find_ais_files(ais_dir: str, times) -> list:
    """DMA daily zips/CSVs covering the given times (aisdk-YYYY-MM-DD.zip)."""
    days = sorted({(t + d).strftime("%Y-%m-%d") for t in times for d in (timedelta(0),)})
    found = []
    for day in days:
        for ext in (".zip", ".csv"):
            p = os.path.join(ais_dir, f"aisdk-{day}{ext}")
            if os.path.exists(p):
                found.append(p)
                break
        else:
            print(f"    WARNING: no AIS file for {day} in {ais_dir}")
    return found
