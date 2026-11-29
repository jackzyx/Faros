"""Risk flags and scores per ship: tables `flags`, `risk` and `risk_timeline` in output\\geoguard.sqlite.

A flag is one suspicious thing a ship did: what, when, where, one sentence, and
points from 0 to 100. A score is what the flags of a ship add up to.

The flags, in four groups:
  general    signs that a ship hides something, whatever it is doing
    dark             seen by radar with no AIS. If a known ship could have been there
                     (possible_ship in the ship list), all flags of that dark ship weigh half
    ais_quiet        its AIS fell silent inside coverage while it was sailing, or the
                     radar saw it while its AIS was not heard
    position_jump    a position that leaps away and back: false positions, or two
                     transmitters using one identity
    watchlist        on the OpenSanctions list (today's list)
    impossible_size  it broadcasts a size no ship has
  cable      cable and pipeline tampering (the flag name ends in _cable or _pipeline)
    anchored_on_     lay still within 0.5 km of the line
    slow_near_       under 3 knots within 1 km of it for 15 minutes or more
    slowed_over_     slowed down by 40% or more while crossing it, then sped up again
    repeated_passes_ crossed the same line 3 times or more in a day
    dark_near_       a dark ship seen within 2 km of it
    likely_to_reach_ the heatmap of a dark or silent ship leads to it within 10 hours
  fishing    fishing in a protected area (Natura 2000 or marine protected area).
             We have no map of where fishing is banned, so this is not "illegal
             fishing", and the first two flags get few points.
    fishing_in_protected_area   it says it is fishing, inside one
    unreported_fishing_pattern  a fishing vessel moving like fishing (1.5 to 5 knots,
                     winding) inside one without saying so
    dark_in_protected_area      a dark ship of 15 m or more inside one (from 15 m an
                     EU fishing vessel must carry AIS)
    likely_to_enter_protected_area  the heatmap of a dark ship that the detector
                     reads as a fishing vessel leads into one
  smuggling
    ship_meeting     two ships under 3 knots within 500 m of each other for 20 minutes
                     or more, 5 km or more from shore, one of them 50 m or longer.
                     Double if the other ship is on the watchlist.
    offshore_loitering  a ship of 50 m or more drifting (under 2 knots, not at anchor)
                     for 6 hours or more, 20 km or more from shore

A ship that is probably just working keeps a fifth of the points of a cable or
smuggling flag, and `excuse` says why:
  - a working type of ship (pilot, rescue, navy, tug, dredger ...)
  - an offshore service ship: 3 in 10 of its positions are beside installations far from shore
  - a ship within 3 km of a rig, platform or wind turbine
  - a ship in an anchorage. Anchorages are found from the data: 2 km squares where three
    or more ships of 50 m or more lay still (written to output\\anchorages.geojson)
  - for a meeting: one of the two meets three or more different ships (a bunker or supply boat)

Scores, 0 to 100:
  - The same flag counts once a day (the strongest one). A flag with an excuse counts
    once in all, so a working ship cannot pile up points day after day.
  - Flags of a group stack: each one closes part of the gap that is left to 100.
  - The general score lifts each of the three activity scores by up to half.
    With no activity flag the activity score stays 0, however high the general score.
  - risk_score is the highest of the three activity scores.
  - A score halves every 24 hours counted from the ship's latest flag. A new flag
    brings every earlier flag back to full weight.
`risk_timeline` has one row for every moment a ship is flagged: the scores right
after it. The score at any later moment is that row times 0.5 ^ (hours since / 24).
`risk` holds the scores at the end of the window, the peak, the rank by peak and
the reason to show.

The scores rank ships for a person to look at. They are not proof of anything.
The points are first guesses: they have not been tuned against known cases.
Built at the end of `python -m ai.run`, after the heatmaps; also written as flags.csv,
risk.csv and risk_timeline.csv in the output folder.
"""
from __future__ import annotations

import os
import sqlite3

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from preprocessing.ais.run import NEAR, UTM, load_cables

from .match import load_infrastructure
from .reach import AROUND, sea_grid

SLOW_KN, LINE_KM, PORT_KM, SHORE_KM = 3.0, 1.0, 3.0, 2.0
HALF_LIFE_H = 24
ACTIVITIES = ("cable", "fishing", "smuggling")
WORKING = {"Pilot", "SAR", "Military", "Law enforcement", "Tug", "Towing", "Towing long/wide", "Dredging", "Diving",
           "Port tender", "Anti-pollution"}
FERRIES = {"Passenger", "HSC"}
WATCH = {"sanction": 60, "mare.shadow": 60, "mare.detained": 30, "poi": 30, "reg.warn": 20}  # points per kind of listing


# 0 at or below a, 1 at or above b, a straight line in between.
def _ramp(x, a, b):
    return np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0, 1)


# 0.5 for a 20 m ship up to 1 for 150 m or more; 0.75 when the length is unknown.
def _size(length):
    length = np.asarray(length, dtype=float)
    return np.where(np.isnan(length), 0.75, 0.5 + 0.5 * _ramp(length, 20, 150))


# Why a ship may simply be working where it is ("" when there is no such reason).
def _excuse(ship_type, service, fixed_km, anchorage):
    return np.where(pd.Series(np.asarray(ship_type, dtype=object)).isin(WORKING), "working ship",
                    np.where(np.asarray(service, dtype=bool), "offshore service ship",
                             np.where(np.asarray(fixed_km) <= 3, "beside a rig, platform or wind turbine",
                                      np.where(np.asarray(anchorage) >= 0.5, "in an anchorage", ""))))


# Flags as a table. `table` gives ship_id, lat and lon; the rest is one value or one per row.
# `excuse` is why the ship is probably just working ("" if there is no such reason).
def _flags(group, table, flag, time, value, detail, points, excuse="") -> pd.DataFrame:
    return pd.DataFrame(dict(ship_id=table["ship_id"].values, flag=flag, group=group, time=pd.to_datetime(np.asarray(time), utc=True),
                             lat=np.round(table["lat"].values.astype(float), 5), lon=np.round(table["lon"].values.astype(float), 5),
                             value=np.round(np.asarray(value, dtype=float), 1), detail=detail, points=np.round(np.asarray(points, dtype=float), 1),
                             excuse=excuse))


# Add to every AIS position what the rules need: metres, distance to the shore, to the nearest
# port and to the nearest installation, whether it lies in an anchorage, and the ship's type
# and length. Returns the positions and the anchorages as shapes.
def prepare(p: pd.DataFrame, ships: pd.DataFrame, dataset: str):
    s = ships.set_index("ship_id")
    p = p.assign(t=pd.to_datetime(p["time"], utc=True), sog=pd.to_numeric(p["sog"], errors="coerce"), cog=pd.to_numeric(p["cog"], errors="coerce"))
    p = p.sort_values(["ship_id", "t"]).reset_index(drop=True)
    xy = gpd.GeoSeries(gpd.points_from_xy(p["lon"], p["lat"]), crs=4326).to_crs(UTM)
    p["x"], p["y"] = xy.x.values, xy.y.values
    p["ship_type"], p["length"] = p["ship_id"].map(s["ship_type"]), p["ship_id"].map(s["length"])

    cost, grid = sea_grid(dataset)  # 1 km grid: the distance from every sea cell to land
    shore = ndimage.distance_transform_edt(np.isfinite(cost))
    col, row = ~grid * (p["x"].values, p["y"].values)
    p["shore_km"] = shore[np.clip(row.astype(int), 0, cost.shape[0] - 1), np.clip(col.astype(int), 0, cost.shape[1] - 1)]
    ports = gpd.read_file(os.path.join(dataset, "infrastructure", "ports", "EMODnet_HA_MainPorts_Ports2025_20251210.shp"),
                          bbox=NEAR.bounds).to_crs(UTM)
    p["port_km"] = cKDTree(np.column_stack([ports.geometry.x, ports.geometry.y])).query(p[["x", "y"]].values)[0] / 1000

    # anchorages: 2 km squares where three or more ships of 50 m or more lay still
    still = p[(p["length"] >= 50) & ((p["nav_status"] == "At anchor") | ((p["sog"] < 0.5) & (p["nav_status"] != "Moored")))]
    used = still.groupby([still["x"] // 2000, still["y"] // 2000])["ship_id"].nunique()
    used = used[used >= 3]
    p["anchorage"] = pd.MultiIndex.from_arrays([p["x"] // 2000, p["y"] // 2000]).isin(used.index)
    squares = shapely.union_all([shapely.box(a * 2000, b * 2000, a * 2000 + 2000, b * 2000 + 2000) for a, b in used.index])
    anchorages = gpd.GeoDataFrame(geometry=list(squares.geoms) if hasattr(squares, "geoms") else [squares], crs=UTM)

    # installations: the wind turbines and platforms, and anything on AIS with no ship type that stayed within
    # 500 m for a day or more, 5 km or more from shore (a rig or a platform; near the shore it is a moored boat)
    infra = load_infrastructure(os.path.join(dataset, "gfw", "infrastructure", "gfw_infrastructure_denmark_structures.csv"), p["t"].min())
    a = p.groupby("ship_id").agg(x=("x", "median"), y=("y", "median"), wide=("x", np.ptp), high=("y", np.ptp), first=("t", "min"), last=("t", "max"),
                                 shore=("shore_km", "median"))
    fixed = a[(a["wide"] < 500) & (a["high"] < 500) & ((a["last"] - a["first"]) >= pd.Timedelta(hours=24)) & (a["shore"] >= 5)
              & (s["ship_type"].reindex(a.index).fillna("Other") == "Other")]
    at = gpd.GeoSeries(gpd.points_from_xy(infra["lon"], infra["lat"]), crs=4326).to_crs(UTM)
    p["fixed_km"] = cKDTree(np.vstack([np.column_stack([at.x, at.y]), fixed[["x", "y"]].values])).query(p[["x", "y"]].values)[0] / 1000
    # an offshore service ship (standby, supply, crew or guard boat): 3 in 10 of its positions or more are within
    # 10 km of an installation and 10 km or more from shore
    p["service"] = p["ship_id"].map(((p["fixed_km"] <= 10) & (p["shore_km"] >= 10)).groupby(p["ship_id"]).mean() >= 0.3)
    return p, anchorages


# The silences: a ship of 15 m or more is not heard for an hour or more, starting while it is sailing
# (1 knot or more), 5 km or more inside the area and within 30 km of the shore, where the receivers hear
# ships well. One row per silence: the last position before it, how long it lasted (`hours`), and where
# and when the ship was heard again (`back_...`, empty if it was not).
def silences(p: pd.DataFrame, dataset: str) -> pd.DataFrame:
    nxt = p.shift(-1)
    same = (p["ship_id"] == nxt["ship_id"]).values
    hours = np.where(same, (nxt["t"] - p["t"]).dt.total_seconds() / 3600, (p["t"].max() - p["t"]).dt.total_seconds() / 3600)
    g = p.assign(hours=hours, back=same, back_time=nxt["t"].where(same), back_lat=nxt["lat"].where(same), back_lon=nxt["lon"].where(same),
                 back_x=nxt["x"].where(same), back_y=nxt["y"].where(same), back_shore=nxt["shore_km"].where(same))
    g = g[(g["hours"] >= 1) & (g["sog"] >= 1) & (g["shore_km"] <= 30) & (g["length"] >= 15) & (~g["back"] | (g["back_shore"] <= 30))]
    edge = gpd.read_file(os.path.join(dataset, "eez", "denmark_eez.geojson")).to_crs(UTM).union_all().boundary
    inside = gpd.GeoSeries(gpd.points_from_xy(g["x"], g["y"])).distance(edge).values >= 5000
    back_inside = gpd.GeoSeries(gpd.points_from_xy(g["back_x"].fillna(g["x"]), g["back_y"].fillna(g["y"]))).distance(edge).values >= 5000
    return g[inside & back_inside]


# The general flags.
def general_flags(ships: pd.DataFrame, p: pd.DataFrame, sightings: pd.DataFrame, dataset: str) -> pd.DataFrame:
    out = []
    dark = ships[ships["kind"] == "dark"].rename(columns={"last_s1_lat": "lat", "last_s1_lon": "lon"})
    out.append(_flags("general", dark, "dark", dark["last_s1_time"], dark["radar_length"],
                      [f"No AIS: seen by radar, about {r.radar_length:.0f} m long, {r.shore_km:.0f} km from shore"
                       + (f" (it could be {r.possible_ship}, whose AIS was not heard at that time)" if isinstance(r.possible_ship, str) else "")
                       for r in dark.itertuples()], 60 * dark["confidence"] * _size(dark["radar_length"]) * dark["doubt"]))

    first = p.groupby("ship_id").first()  # where and when each ship was first heard
    listed = ships[ships["watchlist"].notna() & ships["ship_id"].isin(first.index)].copy()
    listed["lat"], listed["lon"] = listed["ship_id"].map(first["lat"]), listed["ship_id"].map(first["lon"])
    out.append(_flags("general", listed, "watchlist", listed["ship_id"].map(first["t"]), np.nan,
                      ["Listed by OpenSanctions as " + w.replace(";", ", ") + " (today's list: it may have been listed after Nov 2024)" for w in listed["watchlist"]],
                      [max(WATCH.get(k, 20) for k in w.split(";")) for w in listed["watchlist"]]))

    odd = ships[(ships["kind"] == "ais") & (ships["ship_type"] != "Other") & ships["ship_id"].isin(first.index)
                & ((ships["length"] > 410) | ((ships["width"] > 0) & (ships["length"] / ships["width"] > 15)))].copy()
    odd["lat"], odd["lon"] = odd["ship_id"].map(first["lat"]), odd["ship_id"].map(first["lon"])
    out.append(_flags("general", odd, "impossible_size", odd["ship_id"].map(first["t"]), odd["length"],
                      [f"Broadcasts a size no ship has: {r.length:.0f} m long and {r.width:.0f} m wide" for r in odd.itertuples()], 20))

    seen = sightings[sightings["ais_quiet_min"].notna()]
    out.append(_flags("general", seen, "ais_quiet", seen["time_utc"], seen["ais_quiet_min"],
                      [f"AIS not heard for {r.ais_quiet_min:.0f} min while the radar saw the ship, {r.shore_km:.0f} km from shore" for r in seen.itertuples()], 15))

    g = silences(p, dataset)
    out.append(_flags("general", g, "ais_quiet", g["t"], g["hours"],
                      [f"AIS fell silent for {r.hours:.1f} h while sailing at {r.sog:.1f} kn, {r.shore_km:.0f} km from shore" + ("" if r.back else " (not heard again)")
                       for r in g.itertuples()], 15 + 25 * _ramp(g["hours"], 1, 12)))

    # a position that leaps 1 km or more away and back, at least 10 knots faster than the ship sails
    a, c = p.shift(1), p.shift(-1)
    near_in_time = ((a["ship_id"] == p["ship_id"]) & (c["ship_id"] == p["ship_id"])
                    & ((p["t"] - a["t"]) <= pd.Timedelta(minutes=15)) & ((c["t"] - p["t"]) <= pd.Timedelta(minutes=15)))
    ab, bc, ac = np.hypot(p["x"] - a["x"], p["y"] - a["y"]) / 1000, np.hypot(c["x"] - p["x"], c["y"] - p["y"]) / 1000, np.hypot(c["x"] - a["x"], c["y"] - a["y"]) / 1000
    knots = np.minimum(ab / ((p["t"] - a["t"]).dt.total_seconds() / 3600), bc / ((c["t"] - p["t"]).dt.total_seconds() / 3600)) / 1.852
    usual = pd.concat([a["sog"], p["sog"], c["sog"]], axis=1).max(axis=1).fillna(0)
    leap = near_in_time & (np.minimum(ab, bc) >= 1) & (ac < np.minimum(ab, bc) / 2) & (knots > usual + 10)
    j = p[leap].assign(km=np.minimum(ab, bc)[leap])
    out.append(_flags("general", j, "position_jump", j["t"], j["km"],
                      [f"Position leapt {r.km:.0f} km away and back: false positions, or two transmitters on one identity" for r in j.itertuples()],
                      20 + 30 * _ramp(j["km"], 1, 50)))
    return pd.concat(out, ignore_index=True)


# Flags from the heatmap of a dark or silent ship (heatmap.py): where its likely path leads in the next 10 hours.
def heatmap_flags(ships: pd.DataFrame, heat: pd.DataFrame, lines: gpd.GeoDataFrame) -> pd.DataFrame:
    h = heat.merge(ships[["ship_id", "kind", "confidence", "radar_length", "length", "is_fishing", "cable_km", "doubt"]], on="ship_id")
    h["time"] = pd.to_datetime(h["time"], utc=True, format="ISO8601")  # radar times carry milliseconds, silences do not
    dark = h["kind"] == "dark"
    h["weight"] = np.where(dark, h["confidence"] * _size(h["radar_length"]) * h["doubt"], _size(h["length"]))
    kind = h["likeliest_cable"].map(lines.drop_duplicates("cable").set_index("cable")["cable_kind"])
    c = h[(h["likeliest_cable_chance"] >= 0.2) & ~(dark & (h["cable_km"] <= 2))]  # seen at the line already: that has its own flag
    a = h[dark & (h["is_fishing"] == 1) & h["protected_chance"].between(0.2, 0.999)]
    return pd.concat([
        _flags("cable", c, "likely_to_reach_" + np.where(kind[c.index] == "pipeline", "pipeline", "cable"), c["time"], 100 * c["likeliest_cable_chance"],
               [f"Its likely path comes within 2 km of {r.likeliest_cable} in the next 10 hours ({r.likeliest_cable_chance:.0%} chance)" for r in c.itertuples()],
               40 * c["likeliest_cable_chance"] * c["weight"]),
        _flags("fishing", a, "likely_to_enter_protected_area", a["time"], 100 * a["protected_chance"],
               [f"The detector reads it as a fishing vessel, and its likely path enters a protected area in the next 10 hours ({r.protected_chance:.0%} chance)"
                for r in a.itertuples()], 15 * a["protected_chance"] * a["confidence"])], ignore_index=True)


# The cable and pipeline flags.
def line_flags(ships: pd.DataFrame, p: pd.DataFrame, sightings: pd.DataFrame, lines: gpd.GeoDataFrame) -> pd.DataFrame:
    by_ship = p.groupby("ship_id")["sog"]  # the usual speed just before and just after each position: about 40 minutes of it
    p = p.assign(before=by_ship.transform(lambda v: v.shift(1).rolling(8, min_periods=3).median()),
                 after=by_ship.transform(lambda v: v[::-1].shift(1).rolling(8, min_periods=3).median()[::-1]))
    near = gpd.sjoin_nearest(gpd.GeoDataFrame(geometry=gpd.points_from_xy(p["x"], p["y"]), index=p.index, crs=UTM), lines,
                             max_distance=LINE_KM * 1000, distance_col="m")
    near = near[~near.index.duplicated()]
    v = p.loc[near.index].assign(line=near["cable"], kind=np.where(near["cable_kind"] == "pipeline", "pipeline", "cable"), km=near["m"] / 1000)
    v = v[(v["port_km"] > PORT_KM) & (v["shore_km"] > SHORE_KM)].sort_values(["ship_id", "line", "t"])

    # a visit: one ship beside one line, with no break longer than 30 minutes
    new = (v["ship_id"] != v["ship_id"].shift()) | (v["line"] != v["line"].shift()) | (v["t"].diff() > pd.Timedelta(minutes=30))
    v = v.groupby(new.cumsum()).agg(ship_id=("ship_id", "first"), line=("line", "first"), kind=("kind", "first"), start=("t", "min"), end=("t", "max"),
                                    km=("km", "median"), knots=("sog", "median"), at_anchor=("nav_status", lambda x: (x == "At anchor").mean()),
                                    before=("before", "first"), after=("after", "last"), lat=("lat", "median"), lon=("lon", "median"),
                                    anchorage=("anchorage", "mean"), fixed_km=("fixed_km", "min"), ship_type=("ship_type", "first"),
                                    service=("service", "first"), length=("length", "first"), n=("t", "size"))
    v["minutes"] = (v["end"] - v["start"]).dt.total_seconds() / 60
    v["why"] = _excuse(v["ship_type"], v["service"], v["fixed_km"], v["anchorage"])
    v["weight"] = _size(v["length"]) * np.where(v["why"] != "", 0.2, 1)
    v["note"] = np.where(v["why"] != "", " (" + v["why"] + ")", "")
    out = []

    stay = v[(v["minutes"] >= 15) & (v["knots"] < SLOW_KN)]
    lying = (((stay["knots"] < 0.5) | (stay["at_anchor"] >= 0.5)) & (stay["km"] <= 0.5)).values
    out.append(_flags("cable", stay, np.where(lying, "anchored_on_", "slow_near_") + stay["kind"], stay["start"], stay["minutes"] / 60,
                      [f"{'Lay still' if still else 'Slow'} ({r.knots:.1f} kn) for {r.minutes / 60:.1f} h within {r.km:.1f} km of {r.line}{r.note}"
                       for r, still in zip(stay.itertuples(), lying)],
                      100 * _ramp(stay["minutes"], 15, 120) * (1 - 0.5 * stay["km"] / LINE_KM) * stay["weight"], stay["why"].values))

    moving = v[(v["knots"] >= SLOW_KN) & ~v["ship_type"].isin(FERRIES)]
    slowed = moving[(moving["n"] >= 2) & (moving["before"] >= 6) & (moving["after"] >= 0.7 * moving["before"]) & (moving["knots"] <= 0.6 * moving["before"])]
    out.append(_flags("cable", slowed, "slowed_over_" + slowed["kind"], slowed["start"], slowed["knots"],
                      [f"Slowed from {r.before:.1f} to {r.knots:.1f} kn while crossing {r.line}, then sped up again{r.note}" for r in slowed.itertuples()],
                      60 * _ramp(1 - slowed["knots"] / slowed["before"], 0.4, 0.8) * slowed["weight"], slowed["why"].values))

    passes = moving.groupby(["ship_id", "line", moving["start"].dt.floor("D")]).agg(
        passes=("n", "size"), kind=("kind", "first"), time=("start", "last"), lat=("lat", "last"), lon=("lon", "last"),
        weight=("weight", "first"), note=("note", "first"), why=("why", "first")).reset_index()
    passes = passes[passes["passes"] >= 3]
    out.append(_flags("cable", passes, "repeated_passes_" + passes["kind"], passes["time"], passes["passes"],
                      [f"Crossed {r.line} {r.passes} times in one day{r.note}" for r in passes.itertuples()],
                      60 * _ramp(passes["passes"], 2, 6) * passes["weight"], passes["why"].values))

    dark = ships[(ships["kind"] == "dark") & (ships["cable_km"] <= 2)].rename(columns={"last_s1_lat": "lat", "last_s1_lon": "lon"})
    kind = dark["ship_id"].map(sightings.drop_duplicates("ship_id").set_index("ship_id")["cable_kind"])
    out.append(_flags("cable", dark, "dark_near_" + np.where(kind == "pipeline", "pipeline", "cable"), dark["last_s1_time"], dark["cable_km"],
                      [f"No AIS: seen by radar {r.cable_km:.1f} km from {r.cable}" for r in dark.itertuples()],
                      100 * (1 - dark["cable_km"] / 2) * dark["confidence"] * _size(dark["radar_length"]) * dark["doubt"]))
    return pd.concat(out, ignore_index=True)


# The flags for fishing in a protected area.
def fishing_flags(ships: pd.DataFrame, p: pd.DataFrame, dataset: str) -> pd.DataFrame:
    # the marine protected areas and the Natura 2000 sites with a part at sea. The four Baltic fishing
    # closures on disk are left out: three only apply from May to October, the fourth lies off Pomerania.
    areas = []
    for name, column in (("emodnet_marine_protected_areas", "name"), ("emodnet_natura2000_areas", "sitename")):
        g = gpd.read_file(os.path.join(dataset, "fishing_restrictions", name + ".geojson"), bbox=AROUND)
        g = g[g["mar_perc"] > 0] if "mar_perc" in g else g
        areas.append(gpd.GeoDataFrame({"area": g[column]}, geometry=g.geometry.to_crs(UTM).simplify(100).buffer(0), crs=UTM))
    areas = pd.concat(areas, ignore_index=True)

    def inside(x, y, index):  # the protected area each point lies in (points outside any are dropped)
        hit = gpd.sjoin(gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), index=index, crs=UTM), areas, predicate="within")
        return hit[~hit.index.duplicated()]["area"]

    f = p[(p["port_km"] > PORT_KM) & ((p["nav_status"] == "Engaged in fishing")
                                      | ((p["ship_type"] == "Fishing") & p["sog"].between(1.5, 5) & ~p["nav_status"].isin(["Moored", "At anchor"])))]
    area = inside(f["x"], f["y"], f.index)
    f = f.loc[area.index].assign(area=area, said=lambda d: d["nav_status"] == "Engaged in fishing", day=lambda d: d["t"].dt.floor("D"))
    step = np.hypot(f["x"].diff(), f["y"].diff()).where((f["ship_id"] == f["ship_id"].shift()) & (f["t"].diff() <= pd.Timedelta(minutes=10)), 0)
    d = f.assign(step=step).groupby(["ship_id", "day", "said"]).agg(
        hours=("t", lambda t: len(t) * 5 / 60), time=("t", "min"), lat=("lat", "median"), lon=("lon", "median"),
        area=("area", lambda a: a.mode().iat[0]), sailed=("step", "sum"), x0=("x", "first"), y0=("y", "first"), x1=("x", "last"), y1=("y", "last")).reset_index()
    d["winding"] = 1 - np.hypot(d["x1"] - d["x0"], d["y1"] - d["y0"]) / d["sailed"].clip(lower=1)
    out = []
    # Few points for these two: fishing is allowed in most protected areas, and many boats never set
    # their status. Five days of both add up to about 50.
    said = d[d["said"] & (d["hours"] >= 0.5)]
    out.append(_flags("fishing", said, "fishing_in_protected_area", said["time"], said["hours"],
                      [f"Fishing for {r.hours:.1f} h inside the protected area {r.area}" for r in said.itertuples()], 6 * _ramp(said["hours"], 0.5, 6)))
    unsaid = d[~d["said"] & (d["hours"] >= 1) & (d["winding"] >= 0.2)]
    out.append(_flags("fishing", unsaid, "unreported_fishing_pattern", unsaid["time"], unsaid["hours"],
                      [f"Fishing vessel moving like fishing for {r.hours:.1f} h inside the protected area {r.area}, without saying it is fishing" for r in unsaid.itertuples()],
                      10 * _ramp(unsaid["hours"], 1, 6)))

    dark = ships[(ships["kind"] == "dark") & (ships["radar_length"] >= 15)].rename(columns={"last_s1_lat": "lat", "last_s1_lon": "lon"})
    xy = gpd.GeoSeries(gpd.points_from_xy(dark["lon"], dark["lat"]), crs=4326).to_crs(UTM)
    area = inside(xy.x.values, xy.y.values, dark.index)
    dark = dark.loc[area.index].assign(area=area)
    out.append(_flags("fishing", dark, "dark_in_protected_area", dark["last_s1_time"], dark["radar_length"],
                      [f"No AIS: a ship of about {r.radar_length:.0f} m inside the protected area {r.area}" + (", and the detector reads it as a fishing vessel" if r.is_fishing == 1 else "")
                       for r in dark.itertuples()], (20 + 20 * (dark["is_fishing"] == 1)) * dark["confidence"] * dark["doubt"]))
    return pd.concat(out, ignore_index=True)


# The smuggling flags.
def smuggling_flags(ships: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    s = ships.set_index("ship_id")
    out = []

    # two slow ships within 500 m of each other. The AIS path has one position per ship per 5 minutes.
    slow = p[(p["sog"] < SLOW_KN) & (p["port_km"] > PORT_KM) & (p["shore_km"] >= 5) & (p["nav_status"] != "Moored")]
    pairs = []
    for slot, g in slow.groupby(slow["t"].dt.floor("5min")):
        if len(g) > 1:
            xy, ids = g[["x", "y"]].values, g["ship_id"].values
            for i, j in cKDTree(xy).query_pairs(500):
                i, j = (i, j) if ids[i] < ids[j] else (j, i)
                pairs.append((ids[i], ids[j], slot, np.hypot(*(xy[i] - xy[j])), g["lat"].values[i], g["lon"].values[i],
                              g["anchorage"].values[i], min(g["fixed_km"].values[i], g["fixed_km"].values[j])))
    m = pd.DataFrame(pairs, columns=["a", "b", "slot", "apart", "lat", "lon", "anchorage", "fixed_km"]).sort_values(["a", "b", "slot"])
    new = (m["a"] != m["a"].shift()) | (m["b"] != m["b"].shift()) | (m["slot"].diff() > pd.Timedelta(minutes=10))
    m = m.groupby(new.cumsum()).agg(a=("a", "first"), b=("b", "first"), start=("slot", "min"), end=("slot", "max"), apart=("apart", "median"),
                                    lat=("lat", "median"), lon=("lon", "median"), anchorage=("anchorage", "mean"), fixed_km=("fixed_km", "min"))
    m["minutes"] = (m["end"] - m["start"]).dt.total_seconds() / 60 + 5
    m = m[(m["minutes"] >= 20) & (np.fmax(s["length"].reindex(m["a"]).values, s["length"].reindex(m["b"]).values) >= 50)]
    # a ship that meets three or more different ships is a bunker or supply boat doing its rounds
    met = pd.concat([m[["a", "b"]], m[["b", "a"]].set_axis(["a", "b"], axis=1)]).groupby("a")["b"].nunique()
    rounds = set(met[met >= 3].index) | set(p.loc[p["service"], "ship_id"])
    for me, other in (("a", "b"), ("b", "a")):
        t = m.assign(ship_id=m[me], other=m[other])
        why = np.where(s["ship_type"].reindex(t["other"]).isin(WORKING).values, "working ship",
                       np.where((t["ship_id"].isin(rounds) | t["other"].isin(rounds)).values, "a bunker or supply boat on its rounds",
                                _excuse(s["ship_type"].reindex(t["ship_id"]).values, False, t["fixed_km"], t["anchorage"])))
        listed = s["watchlist"].reindex(t["other"]).notna().values
        points = 100 * (0.6 * _ramp(t["minutes"], 20, 120) + 0.4 * (1 - t["apart"] / 500)) * np.where(why != "", 0.2, 1) * np.where(listed, 2, 1)
        out.append(_flags("smuggling", t, "ship_meeting", t["start"], t["minutes"],
                          [f"Within {r.apart:.0f} m of {s.at[r.other, 'name']} for {r.minutes:.0f} min, both under 3 kn" + (" (the other ship is on the watchlist)" if on else "")
                           + (f" ({w})" if w else "") for r, w, on in zip(t.itertuples(), why, listed)], np.minimum(points, 100), why))

    # a ship of 50 m or more that drifts (under 2 knots, not at anchor) for 6 hours or more, 20 km or more from shore
    still = p["sog"] < 2
    new = (p["ship_id"] != p["ship_id"].shift()) | (p["t"].diff() > pd.Timedelta(hours=3)) | ~still.shift(fill_value=False)
    r = p[still].groupby((new & still).cumsum()[still]).agg(ship_id=("ship_id", "first"), start=("t", "min"), end=("t", "max"), lat=("lat", "median"),
                                                           lon=("lon", "median"), shore_km=("shore_km", "median"), anchorage=("anchorage", "mean"),
                                                           at_anchor=("nav_status", lambda x: (x == "At anchor").mean()), fixed_km=("fixed_km", "min"),
                                                           service=("service", "first"), ship_type=("ship_type", "first"), length=("length", "first"))
    r["hours"] = (r["end"] - r["start"]).dt.total_seconds() / 3600
    r = r[(r["hours"] >= 6) & (r["shore_km"] >= 20) & (r["length"] >= 50) & (r["anchorage"] < 0.5) & (r["at_anchor"] < 0.5) & (r["fixed_km"] > 3)
          & ~r["service"] & ~r["ship_type"].isin(WORKING | {"Fishing"})]
    out.append(_flags("smuggling", r, "offshore_loitering", r["start"], r["hours"],
                      [f"Drifted under 2 kn for {x.hours:.0f} h without anchoring, {x.shore_km:.0f} km from shore" for x in r.itertuples()],
                      20 + 40 * _ramp(r["hours"], 6, 48)))
    return pd.concat(out, ignore_index=True)


# Turn the flags into scores. Returns (risk, timeline): one row per ship, and one row per moment a ship is flagged.
def score(flags: pd.DataFrame, end: pd.Timestamp):
    rows, ships = [], []
    for ship, g in flags.sort_values("time").groupby("ship_id"):
        counted = {}  # (flag, day) -> its strongest points so far: the same flag counts once a day,
        for f in g.itertuples():  # and a flag with an excuse (the ship is probably just working) only once in all
            key = (f.group, f.flag, None if f.excuse else f.time.floor("D"))
            counted[key] = max(counted.get(key, 0), f.points)
            stack = {k: 100 * (1 - np.prod([1 - v / 100 for (grp, _, _), v in counted.items() if grp == k])) for k in ("general",) + ACTIVITIES}
            lifted = {k: min(100.0, stack[k] * (1 + 0.5 * stack["general"] / 100)) for k in ACTIVITIES}
            row = dict(ship_id=ship, time=f.time, flag=f.flag, general=stack["general"], **lifted, risk=max(lifted.values()))
            if rows and rows[-1]["ship_id"] == ship and rows[-1]["time"] == f.time:  # several flags at the same moment: one row, after all of them
                rows[-1] = dict(row, flag=rows[-1]["flag"] + ", " + f.flag)
            else:
                rows.append(row)
        mine = pd.DataFrame([r for r in rows[-len(g):] if r["ship_id"] == ship])
        fade = 0.5 ** ((end - mine["time"].iat[-1]).total_seconds() / 3600 / HALF_LIFE_H)  # since its latest flag
        peak = mine.loc[mine["risk"].idxmax()]
        best = g[g["group"].isin(ACTIVITIES)].sort_values("points")
        ships.append(dict(ship_id=ship, risk_score=mine["risk"].iat[-1] * fade, general_score=mine["general"].iat[-1] * fade,
                          **{k + "_score": mine[k].iat[-1] * fade for k in ACTIVITIES}, peak_score=peak["risk"], peak_time=peak["time"],
                          **{"peak_" + k: mine[k].max() for k in ACTIVITIES}, flags=", ".join(dict.fromkeys(g["flag"])), n_flags=len(counted),
                          top_reason=(best if len(best) else g.sort_values("points"))["detail"].iat[-1]))
    risk, timeline = pd.DataFrame(ships).round(1), pd.DataFrame(rows).round(1)
    risk = risk.sort_values(["peak_score", "n_flags"], ascending=False).reset_index(drop=True)
    risk["rank"] = np.arange(1, len(risk) + 1)
    top = set(risk.loc[risk["peak_score"] > 0, "ship_id"].head(10))
    for k in ACTIVITIES:  # the ten most suspicious ships overall, and the three highest of each activity
        top |= set(risk[risk["peak_" + k] > 0].nlargest(3, "peak_" + k)["ship_id"])
    risk["highlight"] = risk["ship_id"].isin(top).astype(int)
    return risk, timeline


# Build the flags and the scores and write them to the ship list and to CSV files.
def build_risk(output: str, dataset: str) -> str:
    con = sqlite3.connect(os.path.join(output, "geoguard.sqlite"))
    ships = pd.read_sql("select * from ships", con)
    ships["doubt"] = np.where(ships["possible_ship"].notna(), 0.5, 1.0)  # a dark ship that could be a known ship: its flags weigh half
    sightings = pd.read_sql("select * from sightings", con)
    p, anchorages = prepare(pd.read_sql("select ship_id, time, lat, lon, sog, cog, nav_status from positions", con), ships, dataset)
    anchorages.to_crs(4326).to_file(os.path.join(output, "anchorages.geojson"), driver="GeoJSON", COORDINATE_PRECISION=5)

    lines = load_cables(dataset)
    heat = pd.read_sql("select * from heatmap", con)
    flags = pd.concat([general_flags(ships, p, sightings, dataset), line_flags(ships, p, sightings, lines), heatmap_flags(ships, heat, lines),
                       fishing_flags(ships, p, dataset), smuggling_flags(ships, p)], ignore_index=True)
    flags = flags[flags["points"] >= 1].sort_values(["time", "ship_id"]).reset_index(drop=True)
    risk, timeline = score(flags, p["t"].max())

    stamp = "%Y-%m-%dT%H:%M:%SZ"
    for table, col in ((flags, "time"), (timeline, "time"), (risk, "peak_time")):
        table[col] = table[col].dt.strftime(stamp)
    for name, table in (("flags", flags), ("risk", risk), ("risk_timeline", timeline)):
        table.to_sql(name, con, index=False, if_exists="replace")
        table.to_csv(os.path.join(output, name + ".csv"), index=False)
    con.commit()
    con.close()
    n = flags.groupby("group")["ship_id"].nunique()
    print(f"    risk: {len(flags):,} flags on {flags['ship_id'].nunique():,} ships (general {n.get('general', 0)}, cable {n.get('cable', 0)}, "
          f"fishing {n.get('fishing', 0)}, smuggling {n.get('smuggling', 0)}); {int((risk['peak_score'] >= 50).sum())} ships peak at 50 or more "
          f"-> {os.path.join(output, 'risk.csv')}")
    return os.path.join(output, "risk.csv")
