from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
CSV = ROOT / "outputs" / "integration" / "incidents.csv"
MIN_DETECTIONS = 5  # drops one-off flickers

incidents = pd.read_csv(CSV)
if (incidents["type"] != "fall_candidate").any():
    raise SystemExit("PPE incidents were already added.")

ppe = pd.read_csv(ROOT / "tracked_incident_report.csv")
ppe = ppe[ppe["detection_count"] >= MIN_DETECTIONS]

new = pd.DataFrame({
    "incident_id": range(len(incidents) + 1, len(incidents) + len(ppe) + 1),
    "type": ppe["violation"].values,
    "start_time": ppe["start_time"].values,
    "end_time": ppe["end_time"].values,
    "track_id": ppe["track_id"].values,
    "zone": "unknown",
    "confidence": ppe["max_confidence"].values,
    "evidence": "integrated_output.mp4",
    "status": "pending",
})
pd.concat([incidents, new]).to_csv(CSV, index=False)
print("Added PPE incidents:", len(new))
