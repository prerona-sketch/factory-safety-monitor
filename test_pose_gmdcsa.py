"""Benchmark PoseFallDetector on GMDCSA-24 for an apples-to-apples comparison
against the legacy full-frame LSTM fall detector (gmdcsa_results.csv).
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

from config import DEFAULT_POSE_MODEL, ROOT, resolve_device
from pose_fall_detector import PoseFallDetector


def evaluate_clip(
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
        return {"error": True, "detected": False, "max_score": 0.0, "frames": 0}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    detector = PoseFallDetector(
        angle_threshold_deg=angle_threshold,
        aspect_threshold=aspect_threshold,
        drop_ratio_threshold=drop_ratio,
        min_hold_seconds=min_hold,
        window_seconds=window_seconds,
        grace_frames=grace_frames,
    )

    frame_idx = 0
    detected = False
    max_score = 0.0

    # Fresh tracker state per clip (reset predictor tracker if present).
    if hasattr(pose_model, "predictor") and pose_model.predictor is not None:
        pose_model.predictor = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        timestamp = frame_idx / fps
        frame_idx += 1

        results = pose_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=device,
            verbose=False,
        )
        p_boxes = results[0].boxes
        p_kpts = results[0].keypoints
        seen_ids = []
        if p_boxes is not None and p_boxes.id is not None and p_kpts is not None:
            coords = p_boxes.xyxy.cpu().tolist()
            tids = p_boxes.id.int().cpu().tolist()
            kpts_data = p_kpts.data.cpu().numpy()
            for bbox, tid, kpts in zip(coords, tids, kpts_data):
                seen_ids.append(tid)
                res = detector.update(tid, timestamp, bbox, kpts)
                if res["fall_score"] > max_score:
                    max_score = res["fall_score"]
                if res["event_status"] == "new_fall_event":
                    detected = True
        detector.close_missing_tracks(seen_ids, timestamp)

    cap.release()
    return {
        "error": False,
        "detected": detected,
        "max_score": round(max_score, 4),
        "frames": frame_idx,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark PoseFallDetector on GMDCSA-24."
    )
    parser.add_argument("--folder", type=Path, default=ROOT / "gmdcsa24")
    parser.add_argument("--pose-model", default=DEFAULT_POSE_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--angle-threshold", type=float, default=55.0)
    parser.add_argument("--aspect-threshold", type=float, default=1.1)
    parser.add_argument("--drop-ratio", type=float, default=0.25)
    parser.add_argument("--min-hold", type=float, default=0.6)
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--grace-frames", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "pose_gmdcsa_results.csv")
    args = parser.parse_args()

    clips = [
        p
        for p in sorted(args.folder.rglob("*.mp4"))
        if p.parent.name.lower() in ("fall", "adl")
    ]
    if not clips:
        raise SystemExit(f"No .mp4 clips found under Fall/ or ADL/ folders in: {args.folder}")

    device = resolve_device(args.device)
    print(f"Loading YOLO-Pose ({args.pose_model}) on {device}...")
    pose_model = YOLO(str(args.pose_model))

    rows = []
    for i, path in enumerate(clips, start=1):
        label = path.parent.name.lower()
        res = evaluate_clip(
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
        rows.append(
            {
                "clip": path.relative_to(args.folder).as_posix(),
                "label": label,
                "pose_detected": res["detected"],
                "max_score": res["max_score"],
                "frames": res["frames"],
                "error": res["error"],
            }
        )
        print(
            f"[{i}/{len(clips)}] {label.upper():4s} | detected={str(res['detected']):5s} | "
            f"max_score={res['max_score']:.3f} | {path.name}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    valid = df[~df["error"]]
    falls = valid[valid["label"] == "fall"]
    normal = valid[valid["label"] == "adl"]
    print("\n=== PoseFallDetector Summary (GMDCSA-24) ===")
    print(f"Falls detected: {int(falls['pose_detected'].sum())}/{len(falls)}")
    print(f"False alarms:   {int(normal['pose_detected'].sum())}/{len(normal)} normal clips")
    print(f"Saved:          {args.out}")

    print("\n=== Per-Subject Breakdown (thresholds fixed prior to evaluation) ===")
    for group_name, subjects in (("Subjects 1-2", ("Subject 1", "Subject 2")), ("Subjects 3-4", ("Subject 3", "Subject 4"))):
        sub = valid[valid["clip"].apply(lambda c: any(s in c for s in subjects))]
        if sub.empty:
            continue
        sf, sn = sub[sub["label"] == "fall"], sub[sub["label"] == "adl"]
        print(f"{group_name}:   falls {int(sf['pose_detected'].sum())}/{len(sf)}, false alarms {int(sn['pose_detected'].sum())}/{len(sn)}")

    old_csv = ROOT / "gmdcsa_results.csv"
    if old_csv.exists():
        old = pd.read_csv(old_csv)
        of, on = old[old["label"] == "fall"], old[old["label"] == "adl"]
        print("\n=== Comparison vs Legacy LSTM ===")
        print(f"Old LSTM:       falls {int(of['old'].sum())}/{len(of)}, false alarms {int(on['old'].sum())}/{len(on)}")
        print(f"Retrained LSTM: falls {int(of['new'].sum())}/{len(of)}, false alarms {int(on['new'].sum())}/{len(on)}")
        print(f"Pose detector:  falls {int(falls['pose_detected'].sum())}/{len(falls)}, false alarms {int(normal['pose_detected'].sum())}/{len(normal)}")


if __name__ == "__main__":
    main()
