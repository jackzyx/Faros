import argparse
import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


IDENTITY_FIELDS = ("ship_id", "mmsi", "name", "ship_type", "kind", "replay_time_utc")
EVENT_FIELDS = ("confidence", "event_start_utc", "event_end_utc", "duration_seconds", "reason", "evidence")
REQUIRED_FIELDS = {*IDENTITY_FIELDS, *EVENT_FIELDS, "rule", "score"}
CONFIDENCE = {"high": 3, "medium": 2, "low": 1}
CATEGORIES = {
    "infrastructure_exposure": {
        "ais": ("cable_proximity",),
        "dark": ("radar_cable_proximity", "critical_infrastructure_proximity"),
    },
    "navigation_movement": {
        "ais": ("low_speed", "implausible_manoeuvres", "route_deviation", "unusual_region"),
    },
    "vessel_encounters": {"ais": ("ship_to_ship",)},
    "ais_radar_consistency": {"ais": ("satellite_position",)},
}


def read_assessments(path):
    assessments = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV fields: {', '.join(sorted(missing))}")
        for row in reader:
            key = tuple(row[field] for field in IDENTITY_FIELDS)
            rule = row["rule"]
            if rule in assessments[key]:
                raise ValueError(f"Duplicate {rule} row for {row['ship_id']} at {row['replay_time_utc']}")
            score = row["score"]
            if score:
                value = Decimal(score)
                if not value.is_finite() or not 0 <= value <= 100:
                    raise ValueError(f"Invalid score for {row['ship_id']} and {rule}: {score}")
            assessments[key][rule] = row
    return assessments


def category_result(rules, assessed):
    rows = [assessed[rule] for rule in rules if rule in assessed]
    scored = [row for row in rows if row["score"]]
    result = {
        "score": "",
        "status": "Unavailable",
        "scored_rules": len(scored),
        "applicable_rules": len(rules),
    }
    if scored:
        winner = max(sorted(scored, key=lambda row: row["rule"]), key=lambda row: (
            Decimal(row["score"]), CONFIDENCE.get(row["confidence"], 0), row["event_end_utc"],
        ))
        result.update({field: winner[field] for field in EVENT_FIELDS})
        result.update(score=winner["score"], status="Scored", driving_rule=winner["rule"])
    elif not rules:
        result["reason"] = "Category requires evidence for a different contact type"
    else:
        reasons = list(dict.fromkeys(row["reason"] for row in rows if row["reason"]))
        result["reason"] = " | ".join(reasons) or "No qualifying rule scores in the replay window"
    return result


def export(source, output):
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must be different files")
    assessments = read_assessments(source)
    fields = [*IDENTITY_FIELDS, *(f"{category}_score" for category in CATEGORIES)]
    for category in CATEGORIES:
        fields.extend(f"{category}_{field}" for field in (
            "status", "driving_rule", "scored_rules", "applicable_rules", *EVENT_FIELDS,
        ))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for key, assessed in sorted(assessments.items()):
            row = dict(zip(IDENTITY_FIELDS, key))
            for category, by_kind in CATEGORIES.items():
                result = category_result(by_kind.get(row["kind"], ()), assessed)
                row.update({f"{category}_{field}": value for field, value in result.items()})
            writer.writerow(row)
    return len(assessments)


def main():
    parser = argparse.ArgumentParser(description="Export four headline scores from the GeoGuard replay CSV.")
    parser.add_argument("--source", type=Path, default=Path("geoguard_data/vessel_risk_scores.csv"))
    parser.add_argument("--output", type=Path, default=Path("geoguard_data/vessel_headline_scores.csv"))
    args = parser.parse_args()
    try:
        count = export(args.source, args.output)
    except (OSError, ValueError, InvalidOperation) as error:
        parser.exit(1, f"Headline export failed: {error}\n")
    print(f"Wrote {count:,} vessel and radar contact rows to {args.output}")


if __name__ == "__main__":
    main()
