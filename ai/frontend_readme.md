# GeoGuard data for the frontend

Danish EEZ, 15 to 19 November 2024. Everything here is precomputed: serve the
folder as static files and read it straight from the browser, no backend needed.
All positions are WGS84 longitude/latitude. All times are UTC, written like
`2024-11-15T05:40:22Z`.

## What is in the folder

| File | Format | One entry is |
|---|---|---|
| `ships.geojson`, `ships.csv` | points / table | one ship object (2,478) |
| `sightings.geojson` | points | one time the radar saw a ship (587) |
| `radar_passes.geojson` | shapes | one radar image: when it was taken and the sea it covered (20) |
| `stops.geojson` | points | one stop of a ship with AIS (5,877) |
| `tracks/<ship_id>.geojson` | one line per file | the AIS path of one ship (2,387) |
| `pictures/<detection_id>.png` | 512 px image | the radar picture of one sighting (587) |
| `risk.csv` | table | the risk scores of one ship (ships with a flag only) |
| `flags.csv` | table | one suspicious thing a ship did, with time and place |
| `risk_timeline.csv` | table | a ship's scores right after each moment it was flagged, for a time slider |
| `heatmaps/<ship_id>.points.geojson` | points | the heatmap of one ship, every half hour |
| `heatmaps/<ship_id>.geojson` | shapes | that ship's reach per hour and its 10-hour path |
| `heatmaps/index.json` | JSON | the ships with a heatmap, the time steps, the "still at the spot" share |
| `layers/eez.geojson` | shape | the Danish EEZ, the area we watch |
| `layers/cables.geojson` | lines | subsea cables: `cable` (its name), `cable_kind` (`telecom` or `power`) |
| `layers/pipelines.geojson` | lines | gas and oil pipelines in use: `cable` (its name), `cable_kind` (`pipeline`) |
| `layers/protected_areas.geojson` | shapes | protected sea areas: `name`, `kind` |
| `layers/anchorages.geojson` | shapes | places where large ships usually wait at anchor, found from the AIS data |

## How the files link

- `ship_id` is in every ship file. For a ship with AIS it is its MMSI. For a ship
  seen only by radar it is an id we made up, like `radar-4E8E_0115`.
- `detection_id` names one radar sighting and its picture.
- `scene_id` links a sighting to the radar pass that made it.
- In `ships`, `has_track` and `has_heatmap` say whether a file exists for that ship.
- A cable or pipeline has the same name in every file (`cable`, `likeliest_cable`),
  so a ship can be linked to its line in `layers/`.

## The two kinds of ship (`kind` in ships)

| `kind` | Ships | Meaning | What it has |
|---|---|---|---|
| `ais` | 2,421 | broadcast AIS | identity, track, stops; sightings if the radar caught it (433 ships) |
| `dark` | 57 | seen by radar, no AIS, within 60 km of the coast | radar fields, picture, heatmap |

A dark ship is a candidate, not a verdict: it may be a ship whose AIS was simply
not received. For 11 of them `possible_ship` names a known ship that could have
been there (it was heard close by, or on course for that spot, within 6 hours):
show those as "probably <name>", and note that their flags weigh half.
Radar sightings with no AIS further than 60 km from the coast are
left out, because AIS is hardly received there. We do not link radar-only ships
between passes, so one dark ship seen in two passes is two ship objects.

## Fields worth knowing

Where and when:

- `lat`, `lon`, `time` (ships): the last known position. For a ship with AIS that
  is its last AIS position; for a dark ship it is where the radar saw it. The
  points are therefore not all from the same moment.
- `last_s1_time`, `last_s1_lat`, `last_s1_lon`, `picture` (ships): its last radar
  sighting and the picture of it. `sightings` counts how often the radar saw the ship.
- `time_utc`, `status` (sightings): when, and `matched` (an AIS ship) or `dark`.
- `ais_quiet_min` (sightings): filled when the ship's AIS had not been heard for
  that many minutes at the radar pass, and we found it where it would have sailed to.
- `time`, `matched`, `dark` (radar passes): when the image was taken and how many
  ships of each status it found. Images a few seconds apart belong to the same overflight.

Identity (ships with AIS):

- `name`, `mmsi`, `imo`, `callsign`, `ship_type`, `destination`, and `length`,
  `width`, `draught` in metres, as the ship broadcast them.
- `names`, `callsigns`, `destinations`: every value it broadcast in the five days,
  separated by ` | `.

Size and direction from the radar:

- `radar_length` (ships) / `radar_length_m` (sightings): length measured by radar, metres.
- `bearing_deg` (0 to 180): the line the ship lies on. `heading_deg` (0 to 360): the
  more likely way along it. `heading_chance`: how likely that way is right (0.5 = cannot tell).
- `bearing_confidence`: `known` (from AIS), `high`, `medium`, `low`, `guess`. Show a
  plain arrow only for `known` and `high`.
- `confidence`: how sure the detector is that it is a ship, 0 to 1. `is_fishing`:
  its guess that it is a fishing vessel; we have not checked that guess.

Cables, pipelines, protected areas, watchlist:

- `cable`, `cable_kind`, `cable_km`: the nearest line on the seabed (telecom cable,
  power cable or pipeline) and its distance. `shore_km`: distance to the coast.
- `near_cable` (stops) marks a stop of 30 minutes or more within 5 km of a cable or
  pipeline and not at a port. `stops_near_cable` (ships) counts them.
- `cable_chance`, `likeliest_cable`, `protected_chance` (ships with a heatmap): chance
  of coming within about 2 km of a cable or pipeline, or into a protected sea area,
  in the next 10 hours.
- `watchlist`: what OpenSanctions lists the ship as, several values joined by `;`:
  `sanction`, `mare.shadow` (shadow fleet), `mare.detained` (held in a port
  inspection), `reg.warn` (warning from a regulator), `poi` (of interest).
  `watchlist_url` opens its page. This is the list of November 2026: a ship marked
  `sanction` may have been listed after November 2024, so write "later sanctioned".
- `picture`: path of the radar picture, relative to this folder. It is a radar image
  coloured for display, not a photo.

Columns not named here are working values of the pipeline and can be ignored.

## Risk scores

A **flag** is one suspicious thing a ship did. `flags.csv` has one row per flag:

| Column | Meaning |
|---|---|
| `ship_id` | the ship |
| `flag` | what it is, for example `slow_near_cable` or `ship_meeting` |
| `group` | `general`, `cable`, `fishing` or `smuggling` |
| `time`, `lat`, `lon` | when and where: a point for the map and the timeline |
| `value` | the main number (hours, minutes, km or metres, depending on the flag) |
| `detail` | one sentence to show, for example "Slow (0.9 kn) for 4.2 h within 0.4 km of NordLink" |
| `points` | how much it weighs, 0 to 100 |
| `excuse` | filled when the ship is probably just working (a pilot boat, a supply boat, a ship in an anchorage): the flag then weighs a fifth |

`cable` covers cables and pipelines (the flag name ends in `_cable` or `_pipeline`).
`fishing` means fishing inside a protected area: we have no map of where fishing
is banned, so do not call it illegal fishing.

`risk.csv` has one row per ship with a flag; the same columns are in `ships`.
A ship that is not in it has no flags: show nothing, not 0.

| Column | Meaning |
|---|---|
| `risk_score` | the headline, 0 to 100: the highest of the three activity scores, at the end of the five days |
| `cable_score`, `fishing_score`, `smuggling_score` | the three activity scores, at the end of the five days |
| `general_score` | how much the ship hides in general (no AIS, silences, false positions, watchlist) |
| `peak_score`, `peak_time` | the highest the headline ever was, and when |
| `peak_cable`, `peak_fishing`, `peak_smuggling` | the same per activity |
| `rank` | 1 = most suspicious, by `peak_score` |
| `highlight` | 1 for the ships to show first: the top ten, plus the top three of each activity |
| `top_reason` | the sentence to show with the score |
| `flags`, `n_flags` | the names of its flags, and how many count |

How a score works: flags of one group stack (never past 100), the general score
lifts each activity score by up to half, and a score **halves every 24 hours**
counted from the ship's latest flag. So scores at the end of the five days are
mostly low: rank and colour by `peak_score`, or use the timeline.

**Time slider.** `risk_timeline.csv` has one row for every moment a ship was flagged: `ship_id`,
`time`, `flag` (the flag or flags raised then), and the scores right after it (`general`, `cable`, `fishing`,
`smuggling`, `risk`). For slider time `T`, take the ship's last row at or before
`T` and multiply its scores by `0.5 ^ (hours since that row / 24)`. Before its
first row a ship has no score.

A score ranks ships for a person to look at. It is not proof of anything, and the
points are first guesses that have not been tuned against known cases.

## Tracks

`tracks/<ship_id>.geojson` is one line. `coordinates[i]` was reached at
`times[i]` with speed `speed_kn[i]` in knots (-1 = not broadcast). There is one
position about every 5 minutes, enough to move a ship along its path.

## Heatmaps and their time slider

A heatmap says where a ship could be in the 10 hours after we lost it. There is
one for every dark ship, and one for every ship with AIS whose signal fell silent
for an hour or more while it was sailing inside coverage. `heatmaps/index.json`
lists them: `id`, `why` ("no AIS: seen by radar" or "AIS fell silent"), `time`
(when the map starts), `lat`, `lon`, `length`, `bounds`. For a ship that fell
silent it also gives `silent_hours` and, if it was heard again, `back_time`,
`back_lat`, `back_lon`: where it really turned up, to show against the map.

`heatmaps/<ship_id>.points.geojson` holds one point per 4 km cell. Its `heat`
property is a list of 20 numbers from 0 to 100: the value at 0.5, 1.0, ... 10.0
hours after `time` (the same steps as `hours` in `index.json`).

For a smooth slider, give a heatmap layer these points and, for slider position
`t`, weight each point by a mix of its two neighbouring values:
`heat[i] * (1 - f) + heat[i + 1] * f`.

`heat` is a display scale, not an exact probability: the travelling heat is
strongest where the ship most likely is at that step, and the spot where it was
last seen fades with time. The exact share of ships still at that spot is
`still` in `index.json`.

In `heatmaps/<ship_id>.geojson`, `kind` is `reach` (the outer limit at that
hour: draw it faintly under the heatmap), `path` (waters it passes through in
10 hours; `level` is the chance in %) or `location` (the heatmap as stepped
bands, for whole hours, if you prefer shapes to points).

## Credits to show on the map

- Radar pictures and sightings: "Contains modified Copernicus Sentinel data 2024".
- Ship tracks: "Contains AIS data from the Danish Maritime Authority" (wording not
  yet confirmed against their terms).
- Cables: TeleGeography (telecom) and "© OpenStreetMap contributors" (power cables
  and pipelines).
- Protected areas: EMODnet Human Activities and HELCOM. EEZ: Flanders Marine
  Institute, Marine Regions. Watchlist: OpenSanctions.
- TeleGeography and OpenSanctions allow non-commercial use only.

## Limits to keep in mind

- The heatmap assumes a dark ship moves like ordinary ships from that spot.
- The radar misses small boats: it sees about 9 in 10 ships over 80 m, 2 in 3
  between 30 and 80 m and 1 in 5 under 30 m. An AIS ship without a sighting is normal.
- AIS paths have one position every 5 minutes and stop at the EEZ line.
- A long stay at anchor can appear as several stops.
- Cables from TeleGeography are schematic, not surveyed routes.
- Nord Stream is not in the pipelines layer: it was blown up in 2022.
