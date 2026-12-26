import csv
from pathlib import Path

FOLDER = Path(__file__).parent / "outputs" / "integration"
INPUT = FOLDER / "fall_detection_log.csv"
OUTPUT = FOLDER / "incidents.csv"
FIELDS = ["incident_id", "type", "start_time", "end_time", "track_id",
          "zone", "confidence", "evidence", "status"]

incidents = []
current = None  # the incident that is still open

with open(INPUT, newline="") as f:
    for row in csv.DictReader(f):
        event = row["event_status"]
        time = float(row["timestamp"])
        prob = float(row["fall_probability"])

        if event == "new_fall_event":
            current = {
                "incident_id": len(incidents) + 1,
                "type": "fall_candidate",
                "start_time": time,
                "end_time": time,
                "track_id": "unknown",
                "zone": "unknown",
                "confidence": prob,
                "evidence": "integrated_output.mp4",
                "status": "pending",
            }
        elif event == "continuing_fall" and current:
            current["end_time"] = time
            current["confidence"] = max(current["confidence"], prob)
        elif event == "fall_event_ended" and current:
            incidents.append(current)
            current = None

# the video may end while a fall is still active
if current:
    incidents.append(current)

with open(OUTPUT, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(incidents)

print("Incidents:", len(incidents))
