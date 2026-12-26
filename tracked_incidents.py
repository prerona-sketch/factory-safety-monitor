
import csv
from collections import defaultdict

with open("tracked_violation_log.csv", "r") as file:
    reader = csv.DictReader(file)
    detections = list(reader)

groups = defaultdict(list)

# Group by worker ID and violation
for detection in detections:
    key = (detection["track_id"], detection["violation"])
    groups[key].append(detection)

incidents = []
time_gap = 1.0

for (track_id, violation), records in groups.items():

    records.sort(key=lambda x: float(x["timestamp"]))

    current_incident = []

    for record in records:

        timestamp = float(record["timestamp"])

        if not current_incident:
            current_incident.append(record)

        else:
            previous_time = float(
                current_incident[-1]["timestamp"]
            )

            if timestamp - previous_time <= time_gap:
                current_incident.append(record)

            else:
                incidents.append(
                    (track_id, violation, current_incident)
                )

                current_incident = [record]

    if current_incident:
        incidents.append(
            (track_id, violation, current_incident)
        )

# Save incident report
with open("tracked_incident_report.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "incident_id",
        "track_id",
        "violation",
        "start_time",
        "end_time",
        "detection_count",
        "max_confidence"
    ])

    for incident_id, (track_id, violation, records) in enumerate(
        incidents, start=1
    ):

        start_time = float(records[0]["timestamp"])
        end_time = float(records[-1]["timestamp"])

        max_confidence = max(
            float(record["confidence"])
            for record in records
        )

        writer.writerow([
            incident_id,
            track_id,
            violation,
            start_time,
            end_time,
            len(records),
            round(max_confidence, 3)
        ])

print("Worker-specific incident grouping completed!")
print("Total incidents:", len(incidents))
print("Saved as tracked_incident_report.csv")
