
import cv2
import csv
from ultralytics import YOLO

model = YOLO("best_new_split.pt")

video = cv2.VideoCapture("construction_test.mp4")

if not video.isOpened():
    print("Error: Could not open video")
    exit()

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output_video.mp4", fourcc, fps, (width, height))

frame_count = 0

with open("violation_log.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "frame_number", "timestamp", "violation",
        "confidence", "x1", "y1", "x2", "y2"
    ])

    while True:
        ret, frame = video.read()

        if not ret:
            break

        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()

        out.write(annotated_frame)

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            if class_name.startswith("no_"):
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                writer.writerow([
                    frame_count + 1,
                    round(frame_count / fps, 2),
                    class_name,
                    round(confidence, 3),
                    x1, y1, x2, y2
                ])

        frame_count += 1

        if frame_count % 25 == 0:
            print(f"Processed {frame_count}/{total_frames} frames")

video.release()
out.release()

print("Annotated video saved successfully!")
print("Violation log saved successfully!")
