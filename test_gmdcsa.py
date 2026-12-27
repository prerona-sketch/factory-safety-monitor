"""Tests the old and new fall models on GMDCSA-24, unseen during training."""
from pathlib import Path

import cv2
import pandas as pd
import torch

from fall_detector import FallDetector

FOLDER = Path("gmdcsa24")
CHECKPOINTS = {
    "old": "fall_model_backup/fall_checkpoints/best_checkpoint_v1.pt",
    "new": "fall_retrain/best_checkpoint_v2.pt",
}

detector = FallDetector()
models = {}
for name, path in CHECKPOINTS.items():
    lstm = type(detector.lstm)()
    lstm.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"])
    models[name] = lstm.eval()


@torch.inference_mode()
def window_features(buffer):
    x = torch.stack([torch.from_numpy(f) for f in buffer]).permute(0, 3, 1, 2).float() / 255
    return detector.cnn((x - detector.mean) / detector.std)


rows = []
for path in sorted(FOLDER.rglob("*.mp4")):
    label = path.parent.name.lower()
    if label not in ("fall", "adl"):
        continue
    video = cv2.VideoCapture(str(path))
    buffer, windows, n = [], [], 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        n += 1
        rgb = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
        buffer = (buffer + [rgb])[-16:]
        if len(buffer) == 16 and (n - 16) % 8 == 0:
            windows.append(window_features(buffer))
    if not windows:
        continue
    batch = torch.stack(windows)
    row = {"clip": path.relative_to(FOLDER).as_posix(), "label": label}
    with torch.inference_mode():
        for name, lstm in models.items():
            row[name] = lstm(batch).softmax(1)[:, 1].max().item() >= 0.9
    rows.append(row)
    print(len(rows), row["clip"], flush=True)

if not rows:
    raise SystemExit("No videos found in gmdcsa24 Fall or ADL folders")

table = pd.DataFrame(rows)
table.to_csv("gmdcsa_results.csv", index=False)
falls, normal = table[table.label == "fall"], table[table.label == "adl"]
for name in models:
    print(f"{name}: falls detected {falls[name].sum()}/{len(falls)}, "
          f"false alarms {normal[name].sum()}/{len(normal)} normal clips")
