
import csv

with open("violation_log.csv", "r") as file:
    reader = csv.DictReader(file)
    detections = list(reader)

# Group detections by violation type
groups = {}

for detection in detections:
    violation = detection["violation"]

    if violation not in groups:
        groups[violation] = []

    groups[violation].append(detection)

incidents = []
incident_id = 1
time_gap = 1.0

for violation, records in groups.items():

    current_incident = []

    for record in records:
        timestamp = float(record["timestamp"])

        if not current_incident:
            current_incident.append(record)

        else:
            previous_time = float(current_incident[-1]["timestamp"])

            if timestamp - previous_time <= time_gap:
                current_incident.append(record)

            else:
                incidents.append(current_incident)
                current_incident = [record]

    if current_incident:
        incidents.append(current_incident)

# Save grouped incidents
with open("incident_report.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "incident_id",
        "violation",
        "start_time",
        "end_time",
        "detection_count",
        "max_confidence"
    ])

    for incident in incidents:
        violation = incident[0]["violation"]

        start_time = float(incident[0]["timestamp"])
        end_time = float(incident[-1]["timestamp"])

        max_confidence = max(
            float(record["confidence"])
            for record in incident
        )

        writer.writerow([
            incident_id,
            violation,
            start_time,
            end_time,
            len(incident),
            round(max_confidence, 3)
        ])

        incident_id += 1

print("Incident grouping completed!")
print("Total incidents:", len(incidents))
print("Saved as incident_report.csv")
