
import cv2
import csv
from ultralytics import YOLO

model = YOLO("best_new_split.pt")

video = cv2.VideoCapture("construction_test.mp4")

if not video.isOpened():
    print("Error: Could not open video")
    exit()

fps = video.get(cv2.CAP_PROP_FPS)
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

frame_count = 0
unassigned_count = 0

with open("tracked_violation_log.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "frame_number",
        "timestamp",
        "track_id",
        "violation",
        "confidence",
        "x1", "y1", "x2", "y2",
        "association_status"
    ])

    while True:

        ret, frame = video.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        boxes = results[0].boxes

        if boxes is not None and boxes.id is not None:

            coordinates = boxes.xyxy.cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist()

            # Collect tracked persons
            persons = []

            for i in range(len(class_ids)):

                class_name = model.names[class_ids[i]]

                if class_name.lower() == "person":

                    persons.append({
                        "track_id": track_ids[i],
                        "box": coordinates[i]
                    })

            # Associate PPE violations with persons
            for i in range(len(class_ids)):

                class_name = model.names[class_ids[i]]

                if not class_name.startswith("no_"):
                    continue

                x1, y1, x2, y2 = coordinates[i]

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                matching_persons = []

                for person in persons:

                    px1, py1, px2, py2 = person["box"]

                    if (px1 <= center_x <= px2 and
                            py1 <= center_y <= py2):

                        area = (px2 - px1) * (py2 - py1)

                        matching_persons.append(
                            (area, person["track_id"])
                        )

                if matching_persons:

                    # Choose the smallest containing person box
                    matching_persons.sort()

                    track_id = matching_persons[0][1]
                    status = "assigned"

                else:

                    track_id = ""
                    status = "unassigned"
                    unassigned_count += 1

                writer.writerow([
                    frame_count + 1,
                    round(frame_count / fps, 2),
                    track_id,
                    class_name,
                    round(confidences[i], 3),
                    int(x1), int(y1), int(x2), int(y2),
                    status
                ])

        frame_count += 1

        if frame_count % 25 == 0:
            print(f"Processed {frame_count}/{total_frames} frames")

video.release()

print("\nTracking violation logging completed!")
print("Unassigned detections:", unassigned_count)
print("Saved as tracked_violation_log.csv")
