"""Group per-frame PPE detections into worker-specific incidents."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

from config import DEFAULT_INCIDENT_GAP_S, TRACKED_INCIDENT_REPORT_CSV, VIOLATION_LOG_CSV


def group_ppe_violations(
    input_csv: Path,
    output_csv: Path,
    time_gap: float = DEFAULT_INCIDENT_GAP_S,
) -> int:
    with open(input_csv, "r", newline="") as f:
        detections = list(csv.DictReader(f))

    groups = defaultdict(list)
    for detection in detections:
        track_id = detection.get("track_id", "") or "unassigned"
        key = (track_id, detection["violation"])
        groups[key].append(detection)

    incidents = []
    for (track_id, violation), records in groups.items():
        records.sort(key=lambda x: float(x["timestamp"]))
        current = []
        for record in records:
            ts = float(record["timestamp"])
            if not current or (ts - float(current[-1]["timestamp"]) <= time_gap):
                current.append(record)
            else:
                incidents.append((track_id, violation, current))
                current = [record]
        if current:
            incidents.append((track_id, violation, current))

    incidents.sort(key=lambda item: (float(item[2][0]["timestamp"]), item[0], item[1]))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "incident_id",
                "track_id",
                "violation",
                "start_time",
                "end_time",
                "detection_count",
                "max_confidence",
                "zone",
            ]
        )
        for incident_id, (track_id, violation, records) in enumerate(incidents, start=1):
            start_time = float(records[0]["timestamp"])
            end_time = float(records[-1]["timestamp"])
            max_confidence = max(float(r["confidence"]) for r in records)
            zone_counts = Counter(
                r.get("zone") for r in records if r.get("zone") and r.get("zone") != "unknown"
            )
            zone = zone_counts.most_common(1)[0][0] if zone_counts else "unknown"
            writer.writerow(
                [
                    incident_id,
                    track_id,
                    violation,
                    start_time,
                    end_time,
                    len(records),
                    round(max_confidence, 3),
                    zone,
                ]
            )
    return len(incidents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Group tracked PPE detections into incidents.")
    parser.add_argument("--input", type=Path, default=VIOLATION_LOG_CSV)
    parser.add_argument("--output", type=Path, default=TRACKED_INCIDENT_REPORT_CSV)
    parser.add_argument("--gap", type=float, default=DEFAULT_INCIDENT_GAP_S)
    args = parser.parse_args()

    total = group_ppe_violations(args.input, args.output, time_gap=args.gap)
    print("Worker-specific incident grouping completed!")
    print(f"Total incidents: {total}")
    print(f"Saved as {args.output}")


if __name__ == "__main__":
    main()
