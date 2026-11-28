# GeoGuard data for the frontend

Danish EEZ, 15 to 19 November 2024. Everything here is precomputed: serve the
folder as static files and read it straight from the browser, no backend needed.
All positions are WGS84 longitude/latitude. All times are UTC, written like
`2024-11-15T05:40:22Z`.

## What is in the folder

| File | Format | One entry is |
|---|---|---|
| `ships.geojson`, `ships.csv` | points / table | one ship object (2,525) |
| `sightings.geojson` | points | one time the radar saw a ship (627) |
| `radar_passes.geojson` | shapes | one radar image: when it was taken and the sea it covered (20) |
| `stops.geojson` | points | one stop of a ship with AIS (5,877) |
| `tracks/<ship_id>.geojson` | one line per file | the AIS path of one ship (2,387) |
| `pictures/<detection_id>.png` | 512 px image | the radar picture of one sighting (627) |
| `heatmaps/<ship_id>.points.geojson` | points | the heatmap of one dark ship, every half hour (74) |
| `heatmaps/<ship_id>.geojson` | shapes | that ship's reach per hour and its 10-hour path |
| `heatmaps/index.json` | JSON | the dark ships, the time steps, the "still at the spot" share |
| `layers/eez.geojson` | shape | the Danish EEZ, the area we watch |
| `layers/cables.geojson` | lines | the subsea cables: `cable` (its name), `cable_kind` (`telecom` or `power`) |
| `layers/protected_areas.geojson` | shapes | protected sea areas: `name`, `kind` |

## How the files link

- `ship_id` is in every ship file. For a ship with AIS it is its MMSI. For a ship
  seen only by radar it is an id we made up, like `radar-4E8E_0115`.
- `detection_id` names one radar sighting and its picture.
- `scene_id` links a sighting to the radar pass that made it.
- In `ships`, `has_track` and `has_heatmap` say whether a file exists for that ship.
- A cable has the same name in every file (`cable`, `likeliest_cable`), so a ship
  can be linked to its line in `layers/cables.geojson`.

## The three kinds of ship (`kind` in ships)

| `kind` | Ships | Meaning | What it has |
|---|---|---|---|
| `ais` | 2,421 | broadcast AIS | identity, track, stops; sightings if the radar caught it (428 ships) |
| `dark` | 74 | seen by radar, no AIS, within 60 km of the coast | radar fields, picture, heatmap |
| `unconfirmed` | 30 | seen by radar, no AIS, further out, where AIS is hardly received | radar fields, picture |

Do not call `unconfirmed` ships dark: the missing AIS proves little out there.
We do not link radar-only ships between passes, so one dark ship seen in two
passes is two ship objects.

## Fields worth knowing

Where and when:

- `lat`, `lon`, `time` (ships): the last known position. For a ship with AIS that
  is its last AIS position; for a radar-only ship it is where the radar saw it.
  The points are therefore not all from the same moment.
- `last_s1_time`, `last_s1_lat`, `last_s1_lon`, `picture` (ships): its last radar
  sighting and the picture of it. 532 ships have one; the radar never caught the
  rest. `sightings` counts how often the radar saw the ship.
- `time_utc`, `status` (sightings): when, and `matched` (an AIS ship), `dark` or
  `unconfirmed`.
- `time`, `matched`, `dark`, `unconfirmed` (radar passes): when the image was taken
  and how many ships of each status it found. Images a few seconds apart belong
  to the same overflight.

Identity (ships with AIS):

- `name`, `mmsi`, `imo`, `callsign`, `ship_type`, `destination`, and `length`,
  `width`, `draught` in metres, as the ship broadcast them.
- `names`, `callsigns`, `destinations`: every value it broadcast in the five days,
  separated by ` | `. More than one name or callsign is worth showing.

Size and direction from the radar:

- `radar_length` (ships) / `radar_length_m` (sightings): length measured by radar, metres.
- `bearing_deg` (0 to 180): the line the ship lies on. `heading_deg` (0 to 360): the
  more likely way along it. `heading_chance`: how likely that way is right (0.5 = cannot tell).
- `bearing_confidence`: `known` (from AIS), `high`, `medium`, `low`, `guess`. Show a
  plain arrow only for `known` and `high`.
- `confidence`: how sure the detector is that it is a ship, 0 to 1. `is_fishing`:
  its guess that it is a fishing vessel; we have not checked that guess.

Cables, protected areas, watchlist:

- `cable`, `cable_km`: the nearest subsea cable to a radar sighting and its distance.
  `shore_km`: distance to the coast.
- `near_cable` (stops) marks a stop of 30 minutes or more within 5 km of a cable
  and not at a port. `stops_near_cable` (ships) counts them.
- `cable_chance`, `likeliest_cable`, `protected_chance` (dark ships): chance of coming
  within about 2 km of a cable, or into a protected sea area, in the next 10 hours.
- `watchlist`: what OpenSanctions lists the ship as, several values joined by `;`:
  `sanction`, `mare.shadow` (shadow fleet), `mare.detained` (held in a port
  inspection), `reg.warn` (warning from a regulator), `poi` (of interest).
  `watchlist_url` opens its page. This is the list of November 2026: a ship marked
  `sanction` may have been listed after November 2024, so write "later sanctioned".
- `picture`: path of the radar picture, relative to this folder. It is a radar image
  coloured for display, not a photo.

Columns not named here are working values of the pipeline and can be ignored.

## Tracks

`tracks/<ship_id>.geojson` is one line. `coordinates[i]` was reached at
`times[i]` with speed `speed_kn[i]` in knots (-1 = not broadcast). There is one
position about every 5 minutes, enough to move a ship along its path.

## The time slider (dark ships)

`heatmaps/<ship_id>.points.geojson` holds one point per 4 km cell. Its `heat`
property is a list of 20 numbers from 0 to 100: the value at 0.5, 1.0, ... 10.0
hours after the sighting (the same steps as `hours` in `index.json`).

For a smooth slider, give a heatmap layer these points and, for slider position
`t`, weight each point by a mix of its two neighbouring values:
`heat[i] * (1 - f) + heat[i + 1] * f`.

`heat` is a display scale, not an exact probability: the travelling heat is
strongest where the ship most likely is at that step, and the spot at the
sighting fades with time. The exact share of ships still at the sighting is
`still` in `index.json` (31 % after half an hour, 22 % after 10 hours).

In `heatmaps/<ship_id>.geojson`, `kind` is `reach` (the outer limit at that
hour: draw it faintly under the heatmap), `path` (waters it passes through in
10 hours; `level` is the chance in %) or `location` (the heatmap as stepped
bands, for whole hours, if you prefer shapes to points).

## Not in this folder

- The risk score per ship. It is being built separately and will arrive as one
  more table with a `ship_id` column.

## Credits to show on the map

- Radar pictures and sightings: "Contains modified Copernicus Sentinel data 2024".
- Ship tracks: "Contains AIS data from the Danish Maritime Authority" (wording not
  yet confirmed against their terms).
- Cables: TeleGeography (telecom) and "© OpenStreetMap contributors" (power).
- Protected areas: EMODnet Human Activities and HELCOM. EEZ: Flanders Marine
  Institute, Marine Regions. Watchlist: OpenSanctions.
- TeleGeography and OpenSanctions allow non-commercial use only.

## Limits to keep in mind

- The heatmap assumes a dark ship moves like ordinary ships from that spot. Its
  accuracy has not been measured yet.
- The radar misses small boats: it sees about 9 in 10 ships over 80 m, 2 in 3
  between 30 and 80 m and 1 in 5 under 30 m. An AIS ship without a sighting is normal.
- AIS paths have one position every 5 minutes and stop at the EEZ line.
- A long stay at anchor can appear as several stops.
- Cables from TeleGeography are schematic, not surveyed routes.
