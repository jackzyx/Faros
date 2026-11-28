"""Match radar detections to AIS and find dark-vessel candidates.

For one scene:
  1. Every AIS ship near the scene gets its position estimated at the exact radar time.
  2. Optional Doppler fix: a ship moving towards/away from the satellite appears
     shifted along the satellite track in the radar image (can be hundreds of m).
     We move the AIS position the same way so they line up.
  3. Detections and ships are paired one-to-one by smallest distance
     (Hungarian algorithm), only if closer than the gate (default 1 km).
  4. Unpaired detections are checked against fixed infrastructure (known wind
     turbines and platforms, and the area of operating wind farms), and against
     ships that already have their match: a long ship is sometimes detected
     twice, and the second detection is a duplicate, not another ship.
     What is left are DARK CANDIDATES: something ship-like the radar saw with
     no AIS broadcast.
  5. Bonus: AIS ships that should be visible (big, on the sea, inside the image)
     but have no detection are listed too. That can mean a small/wooden hull,
     or an AIS position that is false (spoofing).
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon, box
from shapely.prepared import prep


# lat/lon -> flat x/y in metres around latitude lat0 (good enough inside one scene).
def _xy(lat, lon, lat0):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return np.radians(lon) * 6371000 * np.cos(np.radians(lat0)), np.radians(lat) * 6371000


def doppler_shift_m(sog_kn, cog_deg, heading_deg, incidence_deg, slant_range_m, orbit_speed, sign=1.0):
    """Along-track displacement (m) of a moving target in the SAR image.
    Positive = in the direction the satellite flies."""
    v = sog_kn * 0.514444
    look = np.radians(heading_deg + 90.0)  # Sentinel-1 looks to the right
    u = v * np.cos(np.radians(cog_deg) - look)  # ground speed away from the radar
    v_los = u * np.sin(np.radians(incidence_deg))
    return sign * slant_range_m * v_los / orbit_speed


def load_infrastructure(path: str, when: datetime) -> pd.DataFrame:
    """Fixed structures (wind turbines, platforms) active on `when`. Accepts the small
    Danish file gfw_infrastructure_denmark_structures.csv or GFW's raw
    sar_fixed_infrastructure_*.csv."""
    if path is None or not os.path.exists(path):
        print("    note: no infrastructure file, skipping the turbine/platform filter")
        return pd.DataFrame(columns=["lat", "lon", "label"])
    df = pd.read_csv(path)
    if "detection_id" in df.columns:  # raw GFW file: one row per month per structure
        df = df[df["label"] != "noise"].groupby("structure_id").agg(
            lat=("lat", "median"), lon=("lon", "median"), label=("label", "first"),
            structure_start_date=("structure_start_date", "first"),
            structure_end_date=("structure_end_date", "first")).reset_index()
    if "structure_start_date" in df:
        st = pd.to_datetime(df["structure_start_date"], errors="coerce", utc=True)
        en = pd.to_datetime(df["structure_end_date"], errors="coerce", utc=True)
        w = pd.Timestamp(when)
        df = df[(st.isna() | (st <= w + pd.Timedelta(days=31))) & (en.isna() | (en >= w - pd.Timedelta(days=31)))]
    return df[df["label"] != "noise"] if "label" in df else df


# Operating wind farms (EMODnet polygons, in production or under construction)
# as one lon/lat shape, or None if the dataset has no wind farm file.
def load_windfarms(dataset: str):
    import glob

    import geopandas as gpd
    files = glob.glob(os.path.join(dataset, "infrastructure", "windfarms", "*_pg_*.shp"))
    if not files:
        return None
    g = gpd.read_file(files[0], bbox=(3.0, 54.3, 17.0, 58.4))
    return g[g["STATUS"].isin(["Production", "Construction"])].to_crs(4326).union_all()


def match_scene(dets: pd.DataFrame, ships: dict, footprint: Polygon, scene_time: datetime, geo=None,
                meta: dict | None = None, infra: pd.DataFrame | None = None, gate_m: float = 1000.0,
                infra_radius_m: float = 150.0, doppler: bool = True, doppler_sign: float = -1.0,
                min_len_not_seen: float = 50.0, sea_mask_path: str | None = None, max_ais_age_s: float = 600,
                windfarms=None):
    """Returns (detections with match columns, AIS-not-detected table, AIS positions table)."""
    dets = dets.copy().reset_index(drop=True)
    fp = prep(footprint.buffer(0.02))
    lat0 = float(np.mean(footprint.exterior.coords.xy[1]))

    # --- AIS position for each ship at the radar time ---------------------------------
    rows = []
    for s in ships.values():
        p = s.position_at(scene_time)
        if p is None:
            continue
        lat, lon, sog, cog, age = p
        if not fp.contains(Point(lon, lat)):
            continue
        if geo is not None:  # refine with the exact time the radar passed over that spot
            t_exact = geo.time_at(lon, lat)[0]
            p = s.position_at(t_exact)
            if p is None:
                continue
            lat, lon, sog, cog, age = p
        rows.append(dict(mmsi=s.mmsi, name=s.name, ship_type=s.ship_type, ais_length=s.length, imo=s.imo,
                         ais_lat=lat, ais_lon=lon, sog=sog, cog=cog, ais_age_s=age))
    ais = pd.DataFrame(rows)
    print(f"    {len(ais)} AIS ships with a usable position inside the scene")
    if ais.empty:
        ais = pd.DataFrame(columns=["mmsi", "name", "ship_type", "ais_length", "imo", "ais_lat", "ais_lon",
                                    "sog", "cog", "ais_age_s"])
    ais["ais_age_s"] = ais["ais_age_s"].astype(float)
    ais = ais[ais["ais_age_s"] <= max_ais_age_s].reset_index(drop=True)

    # --- Doppler azimuth shift ----------------------------------------------------------
    ais["sar_lat"], ais["sar_lon"] = ais["ais_lat"], ais["ais_lon"]
    if doppler and geo is not None and meta is not None and len(ais):
        inc = geo.incidence_at(ais["ais_lon"].values, ais["ais_lat"].values)
        rng = geo.slant_range_at(ais["ais_lon"].values, ais["ais_lat"].values)
        shift = doppler_shift_m(ais["sog"].values, ais["cog"].values, meta["platform_heading"], inc, rng,
                                meta["orbit_speed"], doppler_sign)
        hd = np.radians(meta["platform_heading"])
        dn, de = shift * np.cos(hd), shift * np.sin(hd)
        ais["sar_lat"] = ais["ais_lat"] + dn / 111_320
        ais["sar_lon"] = ais["ais_lon"] + de / (111_320 * np.cos(np.radians(ais["ais_lat"])))
        ais["doppler_shift_m"] = np.round(shift, 1)

    # --- one-to-one assignment ----------------------------------------------------------
    for c in ("status", "mmsi", "ship_name", "ship_type", "ais_length", "match_distance_m", "ais_age_s", "ais_sog",
              "ais_lat", "ais_lon"):
        dets[c] = np.nan if c not in ("status", "ship_name", "ship_type") else None
    dets["status"] = "dark"
    if len(dets) and len(ais):
        dx, dy = _xy(dets["lat"], dets["lon"], lat0)
        ax, ay = _xy(ais["sar_lat"], ais["sar_lon"], lat0)
        tree = cKDTree(np.column_stack([ax, ay]))
        cand = tree.query_ball_point(np.column_stack([dx, dy]), gate_m)
        ship_idx = sorted({j for c in cand for j in c})
        if ship_idx:
            sub = np.column_stack([ax[ship_idx], ay[ship_idx]])
            D = np.hypot(dx[:, None] - sub[None, :, 0], dy[:, None] - sub[None, :, 1])
            C = np.where(D <= gate_m, D, 1e9)
            ri, ci = linear_sum_assignment(C)
            for r, c in zip(ri, ci):
                if C[r, c] >= 1e9:
                    continue
                a = ais.iloc[ship_idx[c]]
                dets.loc[r, ["status", "mmsi", "ship_name", "ship_type", "ais_length", "match_distance_m",
                             "ais_age_s", "ais_sog", "ais_lat", "ais_lon"]] = [
                    "matched", a["mmsi"], a["name"], a["ship_type"], a["ais_length"], round(float(D[r, c]), 1),
                    round(float(a["ais_age_s"]), 1), round(float(a["sog"]), 1), a["ais_lat"], a["ais_lon"]]
    # --- infrastructure filter for the unmatched ones -------------------------------------
    dets["nearest_infra_m"] = np.nan
    if infra is not None and len(infra) and len(dets):
        ix, iy = _xy(infra["lat"], infra["lon"], lat0)
        dx, dy = _xy(dets["lat"], dets["lon"], lat0)
        d, _ = cKDTree(np.column_stack([ix, iy])).query(np.column_stack([dx, dy]))
        dets["nearest_infra_m"] = np.round(d, 1)
        dets.loc[(dets["status"] == "dark") & (d <= infra_radius_m), "status"] = "infrastructure"
    if windfarms is not None and len(dets):  # inside an operating wind farm: a turbine GFW does not list
        import shapely
        inside = shapely.contains_xy(windfarms, dets["lon"].values, dets["lat"].values)
        dets.loc[(dets["status"] == "dark") & inside, "status"] = "infrastructure"

    # --- nearest AIS ship to every detection; a second detection of a matched ship --------
    dets["nearest_ais_m"], dets["nearest_ais_name"] = np.nan, None
    if len(dets) and len(ais):
        dx, dy = _xy(dets["lat"], dets["lon"], lat0)
        ax, ay = _xy(ais["sar_lat"], ais["sar_lon"], lat0)
        d, j = cKDTree(np.column_stack([ax, ay])).query(np.column_stack([dx, dy]))
        dets["nearest_ais_m"], dets["nearest_ais_name"] = np.round(d, 1), ais["name"].values[j]
        # the AIS position can be anywhere along the hull, so "the same ship" reaches one ship length
        reach = np.maximum(150.0, ais["ais_length"].astype(float).fillna(100.0).values[j])
        dets.loc[(dets["status"] == "dark") & (d <= reach), "status"] = "duplicate"

    # --- AIS ships with no detection --------------------------------------------------------
    matched = set(dets.loc[dets["status"] == "matched", "mmsi"].dropna().astype("int64"))
    nd = ais[~ais["mmsi"].isin(matched)].copy()
    nd = nd[nd["ais_length"].fillna(0) >= min_len_not_seen]
    if sea_mask_path and os.path.exists(sea_mask_path) and len(nd):
        import rasterio
        from pyproj import Transformer
        with rasterio.open(sea_mask_path) as m:
            tr = Transformer.from_crs(4326, m.crs, always_xy=True)
            x, y = tr.transform(nd["ais_lon"].values, nd["ais_lat"].values)
            vals = np.array([v[0] for v in m.sample(list(zip(x, y)))])
            nd = nd[vals == 1]
    if len(dets) and len(nd):
        dx, dy = _xy(dets["lat"], dets["lon"], lat0)
        nx, ny = _xy(nd["sar_lat"], nd["sar_lon"], lat0)
        d, _ = cKDTree(np.column_stack([dx, dy])).query(np.column_stack([nx, ny]))
        nd["nearest_detection_m"] = np.round(d, 1)
    n = dets["status"].value_counts().to_dict()
    print(f"    matched {n.get('matched', 0)}, dark candidates {n.get('dark', 0)}, "
          f"infrastructure {n.get('infrastructure', 0)}, duplicates {n.get('duplicate', 0)}, "
          f"big AIS ships not detected {len(nd)}")
    return dets, nd.reset_index(drop=True), ais


# Save the results of one scene: detections.csv (every detection with its status),
# dark_candidates.csv, ais_not_detected.csv, ais_positions.csv and map.geojson.
# prefix is "" for the main detector and "cfar_" for the baseline.
def write_match_outputs(dets, not_detected, ais, out_dir: str, prefix: str = ""):
    dets.to_csv(os.path.join(out_dir, f"{prefix}detections.csv"), index=False)
    dark = dets[dets["status"] == "dark"]
    dark.to_csv(os.path.join(out_dir, f"{prefix}dark_candidates.csv"), index=False)
    not_detected.to_csv(os.path.join(out_dir, f"{prefix}ais_not_detected.csv"), index=False)
    ais.to_csv(os.path.join(out_dir, f"{prefix}ais_positions.csv"), index=False)
    feats = []

    def clean(d):
        return {k: (None if (isinstance(v, float) and np.isnan(v)) or v is pd.NA else
                    (v.item() if hasattr(v, "item") else v)) for k, v in d.items()}

    for _, r in dets.iterrows():
        feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[r["lon"], r["lat"]]),
                          properties=clean(dict(r, layer="radar_detection"))))
    for _, r in ais.iterrows():
        feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[r["ais_lon"], r["ais_lat"]]),
                          properties=clean(dict(r, layer="ais_position"))))
    with open(os.path.join(out_dir, f"{prefix}map.geojson"), "w") as f:
        json.dump(dict(type="FeatureCollection", features=feats), f, default=str)


# The outline of the part of the scene that was preprocessed (lon/lat polygon).
def footprint_from_meta(meta: dict) -> Polygon:
    fp = Polygon(meta["footprint_lonlat"])
    if meta.get("bbox"):
        fp = fp.intersection(box(*meta["bbox"]))
    return fp
