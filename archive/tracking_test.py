
import cv2
from ultralytics import YOLO

model = YOLO("best_new_split.pt")

video = cv2.VideoCapture("construction_test.mp4")

if not video.isOpened():
    print("Error: Could not open video")
    exit()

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

    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Object Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
