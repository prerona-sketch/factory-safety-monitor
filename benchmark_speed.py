"""Times YOLO tracking and fall detection on the first 200 frames."""
import time

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

from fall_detector import FallDetector

yolo = YOLO("best_new_split.pt")
fall = FallDetector()
video = cv2.VideoCapture("construction_test.mp4")
buffer, yolo_times, fall_times = [], [], []

for n in range(1, 201):
    ok, frame = video.read()
    if not ok:
        break
    start = time.perf_counter()
    yolo.track(frame, persist=True, tracker="bytetrack.yaml", device="cpu", verbose=False)
    yolo_times.append(time.perf_counter() - start)

    buffer = (buffer + [cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)])[-16:]
    if len(buffer) == 16 and (n - 16) % 8 == 0:
        start = time.perf_counter()
        fall.predict(buffer)
        fall_times.append(time.perf_counter() - start)

yolo_times = yolo_times[5:]  # skip warm-up frames
frames = len(yolo_times)
total = sum(yolo_times) + sum(fall_times) / len(fall_times) * frames / 8
result = pd.DataFrame([{
    "device": "cpu", "torch_threads": torch.get_num_threads(), "frames": frames,
    "yolo_ms_per_frame": round(1000 * sum(yolo_times) / frames, 1),
    "fall_ms_per_window": round(1000 * sum(fall_times) / len(fall_times), 1),
    "model_fps": round(frames / total, 2),
}])
result.to_csv("speed_results.csv", index=False)
print(result.T)
