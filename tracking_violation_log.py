"""Standalone PPE-only violation logger (reuses integrated_detection helpers)."""
import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

from config import DEFAULT_YOLO_MODEL, VIOLATION_LOG_CSV, resolve_device
from integrated_detection import extract_frame_violations


def main() -> None:
    parser = argparse.ArgumentParser(description="Log tracked PPE violations from video.")
    parser.add_argument("--video", type=Path, default=Path("construction_test.mp4"))
    parser.add_argument("--model", type=Path, default=DEFAULT_YOLO_MODEL)
    parser.add_argument("--out", type=Path, default=VIOLATION_LOG_CSV)
    parser.add_argument("--box-margin", type=float, default=0.10)
    parser.add_argument("--geometric-ppe", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model = YOLO(str(args.model))
    video = cv2.VideoCapture(str(args.video))
    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps = video.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count = 0
    unassigned_count = 0

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame_number",
                "timestamp",
                "track_id",
                "violation",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
                "zone",
                "association_status",
            ]
        )

        while True:
            ret, frame = video.read()
            if not ret:
                break

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                device=device,
                verbose=False,
            )
            records = extract_frame_violations(
                results[0].boxes,
                model.names,
                margin=args.box_margin,
                geometric_ppe=args.geometric_ppe,
            )
            timestamp = round(frame_count / fps, 2)
            for rec in records:
                if rec["association_status"] == "unassigned":
                    unassigned_count += 1
                x1, y1, x2, y2 = rec["box"]
                writer.writerow(
                    [
                        frame_count + 1,
                        timestamp,
                        rec["track_id"],
                        rec["violation"],
                        rec["confidence"],
                        x1,
                        y1,
                        x2,
                        y2,
                        rec.get("zone", "unknown"),
                        rec["association_status"],
                    ]
                )

            frame_count += 1
            if frame_count % 25 == 0:
                print(f"Processed {frame_count}/{total_frames} frames")

    video.release()
    print(f"\nCompleted! Unassigned detections: {unassigned_count}")
    print(f"Saved as {args.out}")


if __name__ == "__main__":
    main()
