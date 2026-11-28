"""The best bearing we can give each radar sighting.

Three sources, best first:
  ais      the ship was broadcasting and moving: its true course from AIS
  picture  the long axis of the ship in its radar picture (see shape.py)
  traffic  the direction other ships usually travel within 3 km of that spot,
           from the AIS paths

For a ship without AIS, the picture is used when it gives a bearing that is
clear of the satellite's flight path. When the picture gives none, or gives one
along the flight path (which may be radar smear) while the traffic there runs
another way, the traffic direction is used instead.

What comes out, per sighting:
  bearing_deg         the line the ship lies on, 0 to 180 degrees from north
  heading_deg         the more likely way along that line, 0 to 360
  heading_chance      how likely that way is the right one (0.5 = cannot tell)
  bearing_source      ais, picture, picture+traffic, traffic or guess
  bearing_confidence  known, high, medium, low or guess

A guess is the fallback when there is no usable picture and no traffic within
3 km: the direction of traffic further out (10, 30, then 100 km). It is there
so that every sighting has a bearing, not because it is reliable.

How good each confidence level is was checked on ships with AIS, by hiding
their AIS course: see the comment on best_bearing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .shape import HEADING_CHANCE


# Angle between two lines (axes), 0 to 90 degrees.
def _between(a, b):
    return np.abs((a - b + 90) % 180 - 90)


# For each sighting: the usual direction of the other ships that sailed within
# radius_km of it. traffic_bearing_deg is that line; traffic_lane says how
# strongly traffic keeps to it (1 = one clear lane, 0 = all directions);
# traffic_forward is the share of that traffic going the 0-to-180 way along it.
# Fewer than 5 ships nearby gives no answer. A ship's own path is left out.
def traffic_direction(sightings: pd.DataFrame, positions: pd.DataFrame, radius_km: float = 3.0) -> pd.DataFrame:
    p = positions.assign(sog=pd.to_numeric(positions["sog"], errors="coerce"), cog=pd.to_numeric(positions["cog"], errors="coerce"))
    p = p[(p["sog"] > 3) & p["cog"].notna()]
    km = lambda t: np.column_stack([t["lon"] * 111.32 * np.cos(np.radians(56.5)), t["lat"] * 111.32])
    near = cKDTree(km(p)).query_ball_point(km(sightings), radius_km)
    mmsi, cog = p["mmsi"].values, np.radians(p["cog"].values)
    out = []
    for own, idx in zip(sightings["mmsi"].values, near):
        idx = np.asarray(idx, dtype=int)
        idx = idx[mmsi[idx] != own]
        if len(np.unique(mmsi[idx])) < 5:
            out.append((np.nan, np.nan, np.nan))
            continue
        a = cog[idx]
        c, s = np.cos(2 * a).mean(), np.sin(2 * a).mean()  # doubled angles: a line, not a direction
        line = (np.degrees(np.arctan2(s, c)) / 2) % 180
        along = np.cos(a - np.radians(line))
        fwd, back = (along > 0.5).sum(), (along < -0.5).sum()
        out.append((line, np.hypot(c, s), fwd / max(fwd + back, 1)))
    return pd.DataFrame(out, columns=["traffic_bearing_deg", "traffic_lane", "traffic_forward"], index=sightings.index).round(2)


# Combine the sources into one bearing per sighting (columns listed at the top).
# With use_ais off, ships with AIS are treated like dark ones; that is how the
# confidence levels were checked. On 362 moving AIS ships (15 to 19 Nov 2024)
# the bearing was within 20 degrees of the true course for 93 % at "high",
# 75 % at "medium" and 56 % at "low". The heading pointed the right way for
# 92 % when heading_chance was 0.75 or more, and no better than a coin flip
# when it was under 0.6. These ships follow the lanes; a ship that does not
# will be judged worse by the traffic source than these numbers say.
def best_bearing(s: pd.DataFrame, positions: pd.DataFrame, use_ais: bool = True) -> pd.DataFrame:
    s = pd.concat([s, traffic_direction(s, positions)], axis=1)
    # No picture bearing and no traffic within 3 km: guess from the traffic further
    # out (10, then 30, then 100 km), so that every sighting gets some bearing.
    guess = s["picture_bearing_deg"].isna() & s["traffic_bearing_deg"].isna()
    for radius_km in (10.0, 30.0, 100.0):
        todo = guess & s["traffic_bearing_deg"].isna()
        if todo.any():
            s.loc[todo, ["traffic_bearing_deg", "traffic_lane", "traffic_forward"]] = traffic_direction(s[todo], positions, radius_km).values
    pic, trf, lane = s["picture_bearing_deg"], s["traffic_bearing_deg"], s["traffic_lane"]
    has_pic, has_trf = pic.notna(), trf.notna()
    clear_lane = has_trf & (lane >= 0.6)
    agree = has_pic & has_trf & (_between(pic, trf) <= 30)
    smear = has_pic & (s["bearing_along_track"] == 1)  # the picture may show radar smear, not the hull

    use_traffic = (~has_pic & has_trf) | (smear & clear_lane & ~agree)
    bearing = pic.where(~use_traffic, trf)
    source = np.select([use_traffic, agree, has_pic], ["traffic", "picture+traffic", "picture"], default="")
    confidence = np.select(
        [agree | (has_pic & ~smear & (s["radar_length_m"] >= 150)),   # two sources agree, or a large ship seen clearly
         (has_pic & ~smear) | (use_traffic & clear_lane),            # one good source
         bearing.notna()],                                           # a weak source: smear possible, or mixed traffic
        ["high", "medium", "low"], default="")
    source = np.where(guess & bearing.notna(), "guess", source)
    confidence = np.where(guess & bearing.notna(), "guess", confidence)

    # which way along the line: the picture's bright-end hint and the share of traffic going each way
    fwd = np.radians(bearing)
    p_pic = np.where(s["picture_heading_deg"].notna() & ~use_traffic,
                     np.where(np.cos(np.radians(s["picture_heading_deg"]) - fwd) > 0, HEADING_CHANCE, 1 - HEADING_CHANCE), 0.5)
    t_fwd = s["traffic_forward"].where(_between(bearing, trf) <= 30).clip(0.2, 0.8).fillna(0.5)  # traffic share along our line
    t_fwd = np.where(np.cos(np.radians(trf.fillna(0)) - fwd) >= 0, t_fwd, 1 - t_fwd)              # same way round as `bearing`
    odds = p_pic / (1 - p_pic) * t_fwd / (1 - t_fwd)
    chance = odds / (1 + odds)
    heading = np.where(chance >= 0.5, bearing, bearing + 180) % 360
    chance = np.maximum(chance, 1 - chance)

    s["bearing_deg"], s["heading_deg"] = bearing.round(1), np.where(bearing.notna(), np.round(heading, 1), np.nan)
    s["heading_chance"] = np.where(bearing.notna(), np.round(chance, 2), np.nan)
    s["bearing_source"], s["bearing_confidence"] = source, confidence

    if use_ais:  # a ship that broadcasts and moves: its course is simply known
        known = (s["status"] == "matched") & (s["ais_speed_kn"] > 1) & s["ais_course_deg"].notna()
        s.loc[known, "bearing_deg"] = (s.loc[known, "ais_course_deg"] % 180).round(1)
        s.loc[known, "heading_deg"] = s.loc[known, "ais_course_deg"].round(1)
        s.loc[known, ["heading_chance", "bearing_source", "bearing_confidence"]] = [1.0, "ais", "known"]
    return s
