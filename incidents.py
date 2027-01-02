"""Collapse frame/window-level fall detections into incident records.

Supports both legacy full-frame logs (without a ``track_id`` column) and
per-worker pose logs (with ``track_id``), tracking concurrent active falls
separately per worker.
"""
import argparse
import csv
from pathlib import Path
from typing import Dict, List

from config import OUTPUT_DIR

FIELDS = [
    "incident_id",
    "type",
    "start_time",
    "end_time",
    "track_id",
    "zone",
    "confidence",
    "evidence",
    "status",
]


def build_fall_incidents(
    input_csv: Path,
    output_csv: Path,
    evidence: str = "integrated_output.mp4",
) -> List[Dict]:
    incidents: List[Dict] = []
    active_by_track: Dict[str, Dict] = {}

    with open(input_csv, newline="") as f:
        for row in csv.DictReader(f):
            event = row["event_status"]
            time = float(row["timestamp"])
            raw_score = row.get("fall_score") or row.get("fall_probability") or 0.0
            prob = float(raw_score)
            track_id = str(row.get("track_id") or "unknown")

            if event == "new_fall_event":
                active_by_track[track_id] = {
                    "incident_id": len(incidents) + len(active_by_track) + 1,
                    "type": "fall_candidate",
                    "start_time": time,
                    "end_time": time,
                    "track_id": track_id,
                    "zone": str(row.get("zone") or "unknown"),
                    "confidence": prob,
                    "evidence": evidence,
                    "status": "pending",
                }
            elif event == "continuing_fall" and track_id in active_by_track:
                inc = active_by_track[track_id]
                inc["end_time"] = time
                inc["confidence"] = max(inc["confidence"], prob)
                if inc["zone"] == "unknown" and row.get("zone"):
                    inc["zone"] = str(row["zone"])
            elif event == "fall_event_ended" and track_id in active_by_track:
                incidents.append(active_by_track.pop(track_id))

    # Flush any fall events still open at the end of the video.
    for inc in active_by_track.values():
        incidents.append(inc)

    incidents.sort(key=lambda r: (r["start_time"], str(r["track_id"])))
    for i, inc in enumerate(incidents, start=1):
        inc["incident_id"] = i

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(incidents)

    return incidents


def main() -> None:
    parser = argparse.ArgumentParser(description="Group fall log rows into incidents.")
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR / "fall_detection_log.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "incidents.csv")
    parser.add_argument("--evidence", default="integrated_output.mp4")
    args = parser.parse_args()

    incidents = build_fall_incidents(args.input, args.output, evidence=args.evidence)
    print(f"Incidents: {len(incidents)}")


if __name__ == "__main__":
    main()
