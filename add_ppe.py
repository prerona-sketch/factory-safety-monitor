"""Append filtered PPE incidents into outputs/integration/incidents.csv."""
import argparse
from pathlib import Path

import pandas as pd

from config import DEFAULT_MIN_DETECTIONS, INCIDENTS_CSV, TRACKED_INCIDENT_REPORT_CSV


def append_ppe_incidents(
    incidents_csv: Path,
    ppe_csv: Path,
    min_detections: int = DEFAULT_MIN_DETECTIONS,
    evidence: str = "integrated_output.mp4",
) -> int:
    incidents = pd.read_csv(incidents_csv)
    if (incidents["type"] != "fall_candidate").any():
        raise SystemExit("PPE incidents were already added.")

    ppe = pd.read_csv(ppe_csv)
    ppe = ppe[ppe["detection_count"] >= min_detections]

    zones = ppe["zone"].fillna("unknown").values if "zone" in ppe.columns else "unknown"
    new = pd.DataFrame(
        {
            "incident_id": range(len(incidents) + 1, len(incidents) + len(ppe) + 1),
            "type": ppe["violation"].values,
            "start_time": ppe["start_time"].values,
            "end_time": ppe["end_time"].values,
            "track_id": ppe["track_id"].values,
            "zone": zones,
            "confidence": ppe["max_confidence"].values,
            "evidence": evidence,
            "status": "pending",
        }
    )
    if incidents.empty:
        new.to_csv(incidents_csv, index=False)
    else:
        pd.concat([incidents, new], ignore_index=True).to_csv(incidents_csv, index=False)
    return len(new)


def main() -> None:
    parser = argparse.ArgumentParser(description="Append filtered PPE incidents.")
    parser.add_argument("--incidents", type=Path, default=INCIDENTS_CSV)
    parser.add_argument("--ppe", type=Path, default=TRACKED_INCIDENT_REPORT_CSV)
    parser.add_argument("--min-detections", type=int, default=DEFAULT_MIN_DETECTIONS)
    parser.add_argument("--evidence", default="integrated_output.mp4")
    args = parser.parse_args()

    added = append_ppe_incidents(
        args.incidents, args.ppe, args.min_detections, args.evidence
    )
    print(f"Added PPE incidents: {added}")


if __name__ == "__main__":
    main()
