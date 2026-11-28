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
