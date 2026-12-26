
import cv2
import csv
import torch
import numpy as np

from collections import deque
from ultralytics import YOLO
from fall_detector import FallDetector


# ---------------- CONFIGURATION ----------------

VIDEO_PATH = "/content/construction_test.mp4"
YOLO_PATH = "/content/best_new_split.pt"

OUTPUT_VIDEO = "/content/integrated_output.mp4"
OUTPUT_CSV = "/content/fall_detection_log.csv"

SEQUENCE_LENGTH = 16
STRIDE = 8

# Initial threshold; requires later calibration
FALL_THRESHOLD = 0.90

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ---------------- LOAD MODELS ----------------

print("Loading YOLO...")
yolo_model = YOLO(YOLO_PATH)

print("Loading Fall Detector...")
fall_detector = FallDetector()

print("YOLO device:", DEVICE)
print("Fall detector device:", next(fall_detector.cnn.parameters()).device)


# ---------------- OPEN VIDEO ----------------

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    raise RuntimeError("Could not open input video.")

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

frame_buffer = deque(maxlen=SEQUENCE_LENGTH)

frame_count = 0
window_count = 0
fall_events = 0

fall_active = False

# Store prediction results
with open(OUTPUT_CSV, "w", newline="") as file:

    csv_writer = csv.writer(file)

    csv_writer.writerow([
        "window_number",
        "start_frame",
        "end_frame",
        "timestamp",
        "prediction",
        "normal_probability",
        "fall_probability",
        "event_status"
    ])

    print("\nStarting video processing...\n")

    while True:

        ret, frame = video.read()

        if not ret:
            break

        frame_count += 1

        # ---------------- YOLO + TRACKING ----------------

        results = yolo_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=DEVICE,
            verbose=False
        )

        annotated_frame = results[0].plot()

        # ---------------- FRAME PREPROCESSING ----------------

        resized = cv2.resize(
            frame,
            (224, 224)
        )

        rgb_frame = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB
        )

        frame_buffer.append(rgb_frame)

        # ---------------- FALL DETECTION ----------------

        if (
            len(frame_buffer) == SEQUENCE_LENGTH
            and (frame_count - SEQUENCE_LENGTH) % STRIDE == 0
        ):

            window_count += 1

            sequence = np.array(
                frame_buffer,
                dtype=np.uint8
            )

            result = fall_detector.predict(sequence)

            fall_probability = result["fall_probability"]
            normal_probability = result["normal_probability"]

            prediction = result["prediction"]

            # ---------------- EVENT DEDUPLICATION ----------------

            event_status = "none"

            if fall_probability >= FALL_THRESHOLD:

                if not fall_active:

                    fall_events += 1
                    event_status = "new_fall_event"

                else:

                    event_status = "continuing_fall"

                fall_active = True

            else:

                if fall_active:
                    event_status = "fall_event_ended"

                fall_active = False

            timestamp = (frame_count - 1) / fps

            csv_writer.writerow([
                window_count,
                frame_count - SEQUENCE_LENGTH + 1,
                frame_count,
                round(timestamp, 2),
                prediction,
                round(normal_probability, 6),
                round(fall_probability, 6),
                event_status
            ])

            # ---------------- DISPLAY ON VIDEO ----------------

            color = (
                (0, 0, 255)
                if fall_probability >= FALL_THRESHOLD
                else (0, 255, 0)
            )

            cv2.putText(
                annotated_frame,
                f"Fall: {fall_probability:.3f}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2
            )

            cv2.putText(
                annotated_frame,
                f"Prediction: {prediction}",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        writer.write(annotated_frame)

        if frame_count % 50 == 0:

            print(
                f"Processed {frame_count}/{total_frames} frames | "
                f"Windows: {window_count} | "
                f"Fall events: {fall_events}"
            )


# ---------------- CLEANUP ----------------

video.release()
writer.release()

print("\nProcessing completed!")
print("Total frames:", frame_count)
print("Prediction windows:", window_count)
print("Detected fall events:", fall_events)
print("Saved video:", OUTPUT_VIDEO)
print("Saved CSV:", OUTPUT_CSV)
