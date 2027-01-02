"""Stress-test PoseFallDetector on normal construction videos (false alarms only).

Measures false-positive clips, total false fall events, total duration analyzed,
and false alarms per hour across all .mp4 files in a folder (e.g. Pexels clips).
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

from config import DEFAULT_POSE_MODEL, ROOT, resolve_device
from pose_fall_detector import PoseFallDetector


def scan_clip(
    video_path: Path,
    pose_model: YOLO,
    device: str,
    angle_threshold: float,
    aspect_threshold: float,
    drop_ratio: float,
    min_hold: float,
    window_seconds: float,
    grace_frames: int,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"clip": video_path.name, "frames": 0, "duration_s": 0.0, "fall_events": 0, "error": True}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    detector = PoseFallDetector(
        angle_threshold_deg=angle_threshold,
        aspect_threshold=aspect_threshold,
        drop_ratio_threshold=drop_ratio,
        min_hold_seconds=min_hold,
        window_seconds=window_seconds,
        grace_frames=grace_frames,
    )
    if hasattr(pose_model, "predictor") and pose_model.predictor is not None:
        pose_model.predictor = None

    frame_idx = 0
    fall_events = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = frame_idx / fps
        frame_idx += 1
        res = pose_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=device,
            verbose=False,
        )
        p_boxes = res[0].boxes
        p_kpts = res[0].keypoints
        seen_ids = []
        if p_boxes is not None and p_boxes.id is not None and p_kpts is not None:
            coords = p_boxes.xyxy.cpu().tolist()
            tids = p_boxes.id.int().cpu().tolist()
            kpts_data = p_kpts.data.cpu().numpy()
            for bbox, tid, kpts in zip(coords, tids, kpts_data):
                seen_ids.append(tid)
                out = detector.update(tid, ts, bbox, kpts)
                if out["event_status"] == "new_fall_event":
                    fall_events += 1
        detector.close_missing_tracks(seen_ids, ts)

    cap.release()
    return {
        "clip": video_path.name,
        "frames": frame_idx,
        "duration_s": round(frame_idx / fps, 2),
        "fall_events": fall_events,
        "error": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stress-test PoseFallDetector on normal clips.")
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--extra", type=Path, nargs="*", default=[])
    parser.add_argument("--pose-model", default=DEFAULT_POSE_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--angle-threshold", type=float, default=55.0)
    parser.add_argument("--aspect-threshold", type=float, default=1.1)
    parser.add_argument("--drop-ratio", type=float, default=0.25)
    parser.add_argument("--min-hold", type=float, default=0.6)
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--grace-frames", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "pose_normal_results.csv")
    args = parser.parse_args()

    videos = sorted(args.folder.glob("*.mp4")) + [p for p in args.extra if p.exists()]
    if not videos:
        raise SystemExit(f"No .mp4 videos found in {args.folder}")

    device = resolve_device(args.device)
    print(f"Loading YOLO-Pose ({args.pose_model}) on {device}...")
    pose_model = YOLO(str(args.pose_model))

    rows = []
    for i, path in enumerate(videos, start=1):
        row = scan_clip(
            path,
            pose_model,
            device,
            args.angle_threshold,
            args.aspect_threshold,
            args.drop_ratio,
            args.min_hold,
            args.window_seconds,
            args.grace_frames,
        )
        rows.append(row)
        print(
            f"[{i}/{len(videos)}] {row['clip']:25s} | {row['duration_s']:6.2f} s | "
            f"false fall events: {row['fall_events']}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    valid = df[~df["error"]]
    total_s = valid["duration_s"].sum()
    total_ev = int(valid["fall_events"].sum())
    bad_clips = int((valid["fall_events"] > 0).sum())
    per_hr = (total_ev / total_s * 3600.0) if total_s > 0 else 0.0
    print("\n=== Normal Construction Clips Summary ===")
    print(f"Clips with false alarms: {bad_clips}/{len(valid)}")
    print(f"Total false fall events: {total_ev}")
    print(f"Total video duration:    {total_s:.1f} s ({total_s / 60.0:.2f} min)")
    print(f"Projected rate:          {per_hr:.1f} false alarms / hour")
    print(f"Saved:                   {args.out}")


if __name__ == "__main__":
    main()
