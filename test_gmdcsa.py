"""Tests legacy LSTM fall checkpoints on GMDCSA-24 (unseen during training)."""
import argparse
from pathlib import Path

import cv2
import pandas as pd
import torch

from config import (
    DEFAULT_FALL_CHECKPOINT,
    DEFAULT_FALL_RETRAIN_CHECKPOINT,
    ROOT,
    resolve_device,
)
from fall_detector import FallDetector, FallLSTM


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LSTM fall models on GMDCSA-24.")
    parser.add_argument("--folder", type=Path, default=ROOT / "gmdcsa24")
    parser.add_argument("--old-checkpoint", type=Path, default=DEFAULT_FALL_CHECKPOINT)
    parser.add_argument("--new-checkpoint", type=Path, default=DEFAULT_FALL_RETRAIN_CHECKPOINT)
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=ROOT / "gmdcsa_results.csv")
    args = parser.parse_args()

    device = resolve_device(args.device)
    detector = FallDetector(checkpoint_path=args.old_checkpoint, device=device)

    checkpoints = {"old": args.old_checkpoint, "new": args.new_checkpoint}
    models = {}
    for name, path in checkpoints.items():
        if not path.exists():
            print(f"Skipping missing checkpoint '{name}': {path}")
            continue
        lstm = FallLSTM().to(detector.device)
        lstm.load_state_dict(
            torch.load(path, map_location=detector.device, weights_only=True)["model_state_dict"]
        )
        models[name] = lstm.eval()

    if not models:
        raise SystemExit("No checkpoints found to evaluate.")

    @torch.inference_mode()
    def window_features(buffer):
        x = (
            torch.stack([torch.from_numpy(f) for f in buffer])
            .permute(0, 3, 1, 2)
            .float()
            .to(detector.device)
            / 255.0
        )
        return detector.cnn((x - detector.mean) / detector.std)

    rows = []
    for path in sorted(args.folder.rglob("*.mp4")):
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
        video.release()
        if not windows:
            continue
        batch = torch.stack(windows)
        row = {"clip": path.relative_to(args.folder).as_posix(), "label": label}
        with torch.inference_mode():
            for name, lstm in models.items():
                row[name] = lstm(batch).softmax(1)[:, 1].max().item() >= args.threshold
        rows.append(row)
        print(len(rows), row["clip"], flush=True)

    if not rows:
        raise SystemExit(f"No videos found in {args.folder} Fall or ADL folders")

    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    falls, normal = table[table.label == "fall"], table[table.label == "adl"]
    for name in models:
        print(
            f"{name}: falls detected {falls[name].sum()}/{len(falls)}, "
            f"false alarms {normal[name].sum()}/{len(normal)} normal clips"
        )


if __name__ == "__main__":
    main()
