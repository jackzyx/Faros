# GeoGuard

## Import Danish AIS into SQLite

To import additional AIS archives, run the Python importer from the project root.

```powershell
python preprocessing/ais_dk.py dataset/ais_dk --db dataset/ais_output/ships_full.sqlite
```

Use the same database path to continue an existing full AIS import. Completed ZIP files are skipped. An interrupted ZIP is rolled back and retried on the next run. Pass one ZIP path in place of the folder to import a single archive. The SQLite file is written directly and requires no database server.

| SQLite view or table | Contents |
|---|---|
| `vessels` | Ship profiles keyed by resolved vessel ID |
| `vessel_identifiers` | IMO and MMSI links, reported names, callsigns, and dimensions |
| `vessel_reports` | Compact reports, ship links, and source information |
| `ais_sources` | Archive name, CSV member, fingerprint, and ordered headers |

In `vessel_reports`, each set bit in the hexadecimal `field_mask` corresponds to a header whose value appears in `fields_json`, from lowest bit upward. A null mask indicates a legacy row whose JSON array follows the full header order.

## Score GeoGuard vessels

From the project root, run the scorer with Python 3.10 or newer. It uses the SQLite database in `geoguard_data`, the adjacent Sentinel-1 scene metadata, and the optional geographic layers in `dataset`.

```powershell
python preprocessing/score_vessels.py
```

The scorer writes `geoguard_data/risk_scores.sqlite` and `geoguard_data/vessel_risk_scores.csv`. The CSV and the `vessel_risk_scores` view contain one row per ship and applicable rule, with the highest event score in the 24 hours ending at the replay time. The default replay time is the last AIS report. A blank score means `Unavailable`. A numeric zero means the rule was evaluated and returned zero, including fishing exemptions. Each score includes confidence, a reason, and measurements in JSON.

The SQLite table `risk_events` stores assessments across the archive, including their UTC Unix timestamps. It joins to `geoguard.sqlite` by `ship_id`. The `track_quality_flags` table records rejected isolated position jumps. To select an earlier time and refresh the summary without rebuilding event scores, run:

```powershell
python preprocessing/score_vessels.py --summary-only --at 2024-11-17T23:59:59Z
```

The initial scoring parameters follow [scoring_rules.txt](scoring_rules.txt). Movement baselines use earlier UTC days and match by vessel type, length band, operating phase, and 50 km area. Route baselines require at least three prior observed trips on the same directed port pair. Regional novelty uses 50 km zones, at least seven days with six hours of observed AIS coverage per day, and at least 30 comparable vessels. The current five-day bundle has limited history for both rules.

Cable confidence reflects the precision of the TeleGeography and OpenStreetMap routes. Encounter scoring uses distance from the mapped shoreline as a proxy for coastal anchorage distance. Sentinel-1 matching uses the scene's Doppler corrections where available and a provisional position uncertainty model. The compact AIS export supports turning-radius and implied-speed scores from positions. It lacks reported rate of turn and true heading. Calibrate and validate the thresholds against held-out traffic before operational use.

`geoguard_data/dark_radar_risk_scores.csv` and the SQLite view `dark_radar_risk_scores` list both proximity scores for every dark contact across the full archive. The same scores appear in the main replay view when their detection falls in the selected 24 hours. The scorer uses GeoGuard's existing distance to the nearest mapped submarine cable and the date-filtered Global Fishing Watch fixed-infrastructure inventory under `dataset/gfw/infrastructure`. It includes wind and oil or gas structures with high or medium classification confidence. Contacts without a vessel classification retain blank scores. The CSV records proximity, thresholds, and evidence confidence for each assessment.

## Headline risk scores

Create `geoguard_data/vessel_headline_scores.csv` from the existing replay CSV.

```powershell
python preprocessing/export_risk_headlines.py
```

The export uses one row per vessel or radar contact and four score columns. Rule calculations and replay selection happen in the vessel scorer.

| Headline | Underlying rules |
|---|---|
| Infrastructure Exposure | Cable proximity and activity for AIS vessels. Radar cable proximity and critical infrastructure proximity for dark contacts. |
| Navigation & Movement | Low speed or inefficient movement, implausible manoeuvres, route deviation, and unusual region visits. |
| Vessel Encounters | Ship-to-ship activity. |
| AIS–Radar Consistency | AIS versus satellite position. |

The headline score is the highest available rule score in the same 24-hour replay window. Ties go to the higher confidence, then the more recent event, then the rule ID in alphabetical order. The headline carries that rule's event time, confidence, reason, and evidence, plus the counts of scored and applicable rules. A zero is a scored result. If no applicable rule returns a score, the headline is `Unavailable`.
