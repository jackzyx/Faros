"""Merge everything into one ship list: output\\geoguard.sqlite.

One object per ship. A ship with AIS is one object for the whole window, however
many times the radar saw it. A radar sighting with no AIS is its own object,
because a ship with no identity cannot be followed from scene to scene.

A radar sighting ends up as one of two things:
  matched   an AIS ship was there: the sighting belongs to that ship. That
            includes a ship not heard around the radar pass but heard within
            2 hours of it, and found where it would have sailed to
            (ais_quiet_min says how long: see link_quiet_ships)
  dark      no AIS ship, within reach of the shore AIS receivers. If a known
            ship could have been there, possible_ship names it: such a dark
            ship is probably that ship with its AIS not received
A sighting with no AIS more than 60 km from the coast is left out: the shore
receivers mostly do not reach that far, so the missing AIS proves little.
The 60 km comes from these five days: within 60 km of the coast about 9 in 10
radar sightings have an AIS match; between 80 and 150 km none do.

Tables in the file:
  ships       one row per ship object: identity and identity history from AIS,
              how often it stopped (and near a cable), how often the radar saw
              it, the last radar sighting and its picture, the dark flag, and
              whether it is on the OpenSanctions watchlist
  positions   the AIS path: one position per ship every 5 minutes
  sightings   every time the radar saw a ship: time, position, length
              (radar_length_m; length_m is the CNN's own shorter estimate),
              the best bearing and heading we can give it with their source
              and confidence (bearing_deg, heading_deg, bearing_source,
              bearing_confidence, heading_chance; see bearing.py), for a
              matched ship its true course and speed from AIS at that moment
              (ais_course_deg, ais_speed_kn), score, nearest cable and the
              picture
  events      every stop, with the nearest port and cable

Picture paths are relative to the output folder. The ships and sightings tables
are also written as ships.csv and sightings.csv, to open in Excel or VS Code.
It is built at the end of `python -m ai.run`, from the results of the scenes
(output\\scenes) and of the AIS step (output\\ais).
"""
from __future__ import annotations

import glob
import json
import os
import sqlite3

import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

from preprocessing.ais.run import UTM, add_nearest_cable, load_cables

from .bearing import best_bearing
from .detect import dedupe
from .shape import measure

AIS_REACH_KM = 60  # how far from the coast the shore AIS receivers are reliably heard
QUIET_HOURS = 2    # a ship silent for up to this long before a radar pass can still be linked to its sighting


# Distance from each position (lat, lon columns) to the nearest land, in km.
def shore_distance_km(df: pd.DataFrame, dataset: str) -> np.ndarray:
    import geopandas as gpd
    around = (0, 52, 20, 61)  # the coasts around Danish waters
    land = gpd.read_file(os.path.join(dataset, "coastline", "ne_10m_land.shp"), bbox=around).clip(around).to_crs(UTM).union_all()
    pts = gpd.GeoSeries(gpd.points_from_xy(df["lon"], df["lat"]), crs=4326).to_crs(UTM)
    return (pts.distance(land) / 1000).round(1).values


# Every radar sighting of a ship in all scenes: turbines and platforms removed,
# ships seen twice in the overlap of two neighbouring scenes kept once.
def load_sightings(scenes_root: str, dataset: str) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(os.path.join(scenes_root, "*", "detections.csv"))):
        d = pd.read_csv(f)
        scene = os.path.basename(os.path.dirname(f))
        for k in ("crop_png", "crop_tif"):
            d[k.replace("crop", "picture")] = "scenes/" + scene + "/" + d[k]
        with open(os.path.join(os.path.dirname(f), "scene_meta.json")) as fh:
            d["track_deg"] = json.load(fh)["platform_heading"] % 180  # the line the satellite flies along
        # for a matched ship: its true course and speed from AIS at the moment of the picture
        ais = pd.read_csv(os.path.join(os.path.dirname(f), "ais_positions.csv"))
        d["beside_length"] = d["nearest_ais_name"].map(ais.drop_duplicates("name").set_index("name")["ais_length"])  # the AIS ship next to it
        ais = ais.rename(columns={"cog": "ais_course_deg", "sog": "ais_speed_kn"})[["mmsi", "ais_course_deg", "ais_speed_kn"]]
        parts.append(d.merge(ais.round(1), on="mmsi", how="left") if len(ais) else d)
    parts = [d for d in parts if len(d)]
    if not parts:
        return pd.DataFrame()
    s = pd.concat(parts, ignore_index=True)
    s = s[s["status"].isin(["matched", "dark"])].copy()
    # A detection with no AIS within two ship lengths of an AIS ship is that ship's own echo: the bright
    # streaks a strong ship throws across the picture, or a second piece of a long hull. At 10 m the
    # radar cannot tell that from a ship lying alongside, so it is not counted as a ship.
    echo = (s["status"] == "dark") & (s["nearest_ais_m"] <= 2 * s["beside_length"])
    print(f"    {int(echo.sum())} detections with no AIS left out as the echo of the AIS ship beside them")
    s = s[~echo].copy()
    s["rank"] = (s["status"] == "matched") + s["confidence"]  # in an overlap, keep the matched one
    s = dedupe(s, radius_m=200, max_dt_s=120, by="rank")
    # The same spot (within 150 m) in two passes an hour or more apart, with no AIS either time, is
    # something fixed in the water (a turbine close to shore, a pier, a wreck) and not a ship.
    lone = s[s["status"] == "dark"]
    hours = (pd.to_datetime(lone["time_utc"], utc=True) - pd.Timestamp("2000-01-01", tz="UTC")).dt.total_seconds().values / 3600
    spots = np.column_stack([lone["lon"] * 111.19 * np.cos(np.radians(lone["lat"])), lone["lat"] * 111.19])  # km: good enough for 150 m
    fixed = {i for a, b in cKDTree(spots).query_pairs(0.15) if abs(hours[a] - hours[b]) >= 1 for i in (lone.index[a], lone.index[b])}
    print(f"    {len(fixed)} detections with no AIS left out as fixed objects: seen at the same spot in two passes")
    s = s.drop(index=list(fixed))
    s["ship_id"] = [str(int(m)) if st == "matched" else f"radar-{i}"
                    for m, st, i in zip(s["mmsi"], s["status"], s["detection_id"])]
    s = add_nearest_cable(s, load_cables(dataset))

    # size and bearing of each ship, measured in its radar cut-out (see shape.py)
    shapes = []
    for r in s.itertuples():
        with rasterio.open(os.path.join(os.path.dirname(scenes_root), r.picture_tif)) as f:
            shapes.append(measure(f.read(1), f.read(2), r.length_m))
    s[["radar_length_m", "picture_bearing_deg", "picture_heading_deg"]] = np.round(np.array(shapes, dtype=float), 1)
    # a bearing that lies along the satellite's flight path may be radar smear and not the hull
    off = np.abs((s["picture_bearing_deg"] - s["track_deg"] + 90) % 180 - 90)
    s["bearing_along_track"] = (off <= 20).where(s["picture_bearing_deg"].notna())
    for k in ("ais_course_deg", "ais_speed_kn"):
        if k not in s:
            s[k] = np.nan
    return s[["ship_id", "detection_id", "scene_id", "time_utc", "lat", "lon", "radar_length_m", "picture_bearing_deg",
              "picture_heading_deg", "bearing_along_track", "ais_course_deg", "ais_speed_kn", "length_m", "confidence", "is_vessel",
              "is_fishing", "status", "mmsi", "ship_name", "ship_type", "ais_length", "match_distance_m",
              "nearest_ais_m", "nearest_ais_name", "cable", "cable_kind", "cable_km", "picture_png", "picture_tif"]]


# Give a sighting with no AIS back to its ship when that ship had only fallen silent.
# The matcher (match.py) needs an AIS message within 10 minutes of the radar pass, but the
# shore receivers lose ships for longer than that. So here we look further: at every ship
# that was not heard around the pass but was heard in the 6 hours before or after it.
#   - Heard within 2 hours: it is sailed on from its last position before the pass (or back
#     from its first one after) at that speed and course. If a radar ship of its length
#     (within 35%, by either of the two radar lengths) lies where that puts it (within 1 km
#     plus a tenth of the distance sailed), the sighting is that ship. `ais_quiet_min` keeps
#     how long before or after the pass it was heard.
#   - Less sure than that, but it could have been there: the sighting stays dark and
#     `possible_ship` names the ship. That is a ship of the right length that was last or
#     next heard within 1.5 km of the spot, or roughly on course for it (within 2 km plus
#     three tenths of the distance sailed), or drifting close enough to have reached it.
def link_quiet_ships(sightings: pd.DataFrame, positions: pd.DataFrame, ships: pd.DataFrame) -> pd.DataFrame:
    p = positions.assign(t=pd.to_datetime(positions["time"], utc=True), sog=pd.to_numeric(positions["sog"], errors="coerce").fillna(0),
                         cog=pd.to_numeric(positions["cog"], errors="coerce").fillna(0)).sort_values("t")
    known = ships.set_index("ship_id")
    when = pd.to_datetime(sightings["time_utc"], utc=True)
    sightings["ais_quiet_min"], sightings["possible_ship"] = np.nan, None
    taken = set()  # a ship is linked to one sighting per radar pass
    for i in sightings.index[sightings["status"] == "dark"]:
        s, at = sightings.loc[i], when[i]
        w = p[(p["t"] >= at - pd.Timedelta(hours=6)) & (p["t"] <= at + pd.Timedelta(hours=6))]
        heard = w.loc[(w["t"] - at).abs() <= pd.Timedelta(minutes=10), "ship_id"]  # on AIS at the pass: the matcher already had these
        w = w[~w["ship_id"].isin(heard)]
        fix = pd.concat([w[w["t"] < at].groupby("ship_id").last().assign(way=1),                   # its last position before the pass: sail it on
                         w[w["t"] > at].groupby("ship_id").first().assign(way=-1)]).reset_index()  # its first one after: sail it back
        if fix.empty:
            continue
        hours = (at - fix["t"]).dt.total_seconds().abs() / 3600
        run = fix["sog"] * 1.852 * hours  # km sailed in between, at that speed and course
        course = np.radians(fix["cog"])
        north, east = (fix["lat"] - s["lat"]) * 111.19, (fix["lon"] - s["lon"]) * 111.19 * np.cos(np.radians(s["lat"]))
        away = np.hypot(north, east)                                                              # from that position to the radar ship
        miss = np.hypot(north + fix["way"] * run * np.cos(course), east + fix["way"] * run * np.sin(course))  # from where sailing puts it
        length = known["length"].reindex(fix["ship_id"]).values
        # the radar gives two lengths (radar_length_m, and the detector's own length_m): either may fit,
        # because a moving ship smears along the satellite's path and the first one then reads too long
        fits = (np.abs(length - s["radar_length_m"]) <= 0.35 * length) | (np.abs(length - s["length_m"]) <= 0.35 * length)
        free = np.array([(k, at.floor("h")) not in taken for k in fix["ship_id"]])
        sure = fits & free & (hours <= QUIET_HOURS) & (miss <= 1 + 0.1 * run)
        could = fits & ((away <= 1.5) | ((fix["sog"] >= 2) & (miss <= 2 + 0.3 * run)) | ((fix["sog"] < 2) & (away <= 3.7 * hours + 1)))
        if sure.any():
            f = fix.loc[miss[sure].idxmin()]
            k = f["ship_id"]
            taken.add((k, at.floor("h")))
            sightings.loc[i, ["status", "ship_id", "mmsi", "ship_name", "ship_type", "ais_length", "match_distance_m", "ais_course_deg",
                              "ais_speed_kn", "ais_quiet_min"]] = ["matched", k, float(k), known.at[k, "name"], known.at[k, "ship_type"], known.at[k, "length"],
                                                                   round(miss[f.name] * 1000, 1), f["cog"], f["sog"], round(hours[f.name] * 60)]
        elif could.any():
            k = fix.at[miss.where(fix["sog"] >= 2, away)[could].idxmin(), "ship_id"]  # the closest of them
            sightings.at[i, "possible_ship"] = known.at[k, "name"] if isinstance(known.at[k, "name"], str) else k
    return sightings


# Mark the ships that are on the OpenSanctions maritime list: `watchlist` holds
# why (sanction, mare.shadow = shadow fleet, mare.detained = detained in port).
# Matched by IMO number, then by MMSI. It is today's list, so a ship may have
# been listed after Nov 2024; `watchlist_url` leads to the dates.
def add_watchlist(ships: pd.DataFrame, dataset: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(dataset, "watchlists", "opensanctions_maritime_*.csv")))
    if not files:
        return ships.assign(watchlist=None, watchlist_url=None)
    w = pd.read_csv(files[-1], dtype=str)
    w = w[w["type"] == "VESSEL"]
    by_imo = w.dropna(subset=["imo"]).assign(key=lambda d: d["imo"].str.replace("IMO", "")).drop_duplicates("key").set_index("key")
    by_mmsi = w.dropna(subset=["mmsi"]).assign(key=lambda d: d["mmsi"].str.split(";")).explode("key").drop_duplicates("key").set_index("key")
    imo = ships["imo"].astype(str).str.extract(r"(\d{7})")[0]
    mmsi = pd.to_numeric(ships["mmsi"], errors="coerce").astype("Int64").astype(str)
    for col, src in (("watchlist", "risk"), ("watchlist_url", "url")):
        ships[col] = imo.map(by_imo[src]).fillna(mmsi.map(by_mmsi[src]))
    return ships


# Build the ship list and write it to <output>\geoguard.sqlite.
def build_ship_list(output: str, dataset: str) -> str | None:
    ais_dir = os.path.join(output, "ais")
    if not os.path.exists(os.path.join(ais_dir, "ships.csv")):
        print("    no AIS paths yet: run `python -m preprocessing.ais.run` first, then this again")
        return None
    ships = pd.read_csv(os.path.join(ais_dir, "ships.csv"))
    positions = pd.read_csv(os.path.join(ais_dir, "positions.csv"))
    events = pd.read_csv(os.path.join(ais_dir, "events.csv"))
    sightings = load_sightings(os.path.join(output, "scenes"), dataset)
    for t in (ships, positions, events):
        t.insert(0, "ship_id", t["mmsi"].astype(str))

    # A sighting with no AIS: first see whether it is a ship that had only fallen silent. Then keep it
    # as dark only where the shore receivers reach; further out the missing AIS proves little.
    far = 0
    if len(sightings):
        sightings = link_quiet_ships(sightings, positions, ships)
        sightings["shore_km"] = shore_distance_km(sightings, dataset)
        out_of_reach = (sightings["status"] == "dark") & (sightings["shore_km"] > AIS_REACH_KM)
        far, sightings = int(out_of_reach.sum()), sightings[~out_of_reach].reset_index(drop=True)
        sightings = best_bearing(sightings, positions)  # the best bearing and heading for each sighting (bearing.py)

    # AIS ships: add their stops and their radar sightings
    stops = events.groupby("ship_id").agg(stops=("hours", "size"), stops_near_cable=("near_cable", "sum"))
    ships = ships.merge(stops, on="ship_id", how="left")
    seen = sightings[sightings["status"] == "matched"] if len(sightings) else sightings
    if len(seen):
        last = seen.sort_values("time_utc").groupby("ship_id").agg(
            sightings=("time_utc", "size"), last_s1_time=("time_utc", "last"), last_s1_lat=("lat", "last"),
            last_s1_lon=("lon", "last"), last_s1_picture=("picture_png", "last"), radar_length=("radar_length_m", "median"),
            name_seen=("ship_name", "last"), type_seen=("ship_type", "last"), length_seen=("ais_length", "last"))
        ships = ships.merge(last, on="ship_id", how="outer")  # outer: a matched ship just outside the area still counts
        ships["mmsi"] = ships["mmsi"].fillna(pd.to_numeric(ships["ship_id"], errors="coerce"))
        for k, v in (("name", "name_seen"), ("ship_type", "type_seen"), ("length", "length_seen")):
            ships[k] = ships[k].fillna(ships[v])
        ships = ships.drop(columns=["name_seen", "type_seen", "length_seen"])
    ships["kind"], ships["dark"] = "ais", 0
    ships = add_watchlist(ships, dataset)

    # radar sightings with no AIS (the dark ships): one object each
    alone = sightings[sightings["status"] != "matched"] if len(sightings) else sightings
    if len(alone):
        alone = pd.DataFrame(dict(
            ship_id=alone["ship_id"], kind=alone["status"], dark=(alone["status"] == "dark").astype(int), sightings=1,
            last_s1_time=alone["time_utc"], last_s1_lat=alone["lat"], last_s1_lon=alone["lon"],
            last_s1_picture=alone["picture_png"], radar_length=alone["radar_length_m"],
            bearing_deg=alone["bearing_deg"], heading_deg=alone["heading_deg"], heading_chance=alone["heading_chance"],
            bearing_source=alone["bearing_source"], bearing_confidence=alone["bearing_confidence"],
            is_fishing=alone["is_fishing"],
            confidence=alone["confidence"], cable=alone["cable"], cable_km=alone["cable_km"],
            shore_km=alone["shore_km"], possible_ship=alone["possible_ship"],
            nearest_ais_km=(alone["nearest_ais_m"] / 1000).round(1), nearest_ais_name=alone["nearest_ais_name"]))
        ships = pd.concat([ships, alone], ignore_index=True)
    for k in ("stops", "stops_near_cable", "sightings"):
        ships[k] = ships[k].fillna(0).astype(int) if k in ships else 0

    db = os.path.join(output, "geoguard.sqlite")
    if os.path.exists(db):
        os.remove(db)
    con = sqlite3.connect(db)
    for name, table in (("ships", ships), ("positions", positions), ("sightings", sightings), ("events", events)):
        if len(table):
            table.to_sql(name, con, index=False)
            con.execute(f"CREATE INDEX {name}_ship ON {name}(ship_id)")
    con.commit()
    con.close()
    # the two small tables also as CSV, for a quick look in Excel or VS Code
    ships.to_csv(os.path.join(output, "ships.csv"), index=False)
    sightings.to_csv(os.path.join(output, "sightings.csv"), index=False)
    n = ships["kind"].value_counts()
    print(f"    {len(ships):,} ship objects: {n.get('ais', 0):,} with AIS ({int(((ships['kind'] == 'ais') & (ships['sightings'] > 0)).sum()):,} "
          f"of them seen by radar, {int(ships['watchlist'].notna().sum()):,} on the watchlist) and {n.get('dark', 0):,} dark ships -> {db}")
    if len(sightings):
        print(f"    {int(sightings['ais_quiet_min'].notna().sum())} sightings given back to a ship that had fallen silent, "
              f"{int(sightings['possible_ship'].notna().sum())} dark ships could be a known ship; "
              f"{far} sightings with no AIS beyond {AIS_REACH_KM} km from the coast left out")
    return db
