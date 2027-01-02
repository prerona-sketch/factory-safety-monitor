"""Single-pass video detection pipeline for PPE, falls, zones, and forklifts.

Reads the input video once, runs YOLO+ByteTrack for PPE/person/forklift
tracking, optionally links YOLO-Pose tracks to PPE worker IDs by IoU, tags
events with camera polygon zones, checks forklift-person proximity, writes both
CSV logs, and transcodes the annotated video to H.264 for Streamlit replay.
"""
import argparse
from collections import deque
import csv
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    DEFAULT_FALL_CHECKPOINT,
    DEFAULT_FALL_THRESHOLD,
    DEFAULT_POSE_MODEL,
    DEFAULT_YOLO_MODEL,
    H264_VIDEO_NAME,
    OUTPUT_DIR,
    RAW_VIDEO_NAME,
    SEQUENCE_LENGTH,
    STRIDE,
    VIOLATION_LOG_CSV,
    resolve_device,
)
from pose_fall_detector import PoseFallDetector
from safety_rules import (
    check_forklift_proximity,
    check_zone_intrusions,
    ground_point,
    load_zones,
    match_pose_to_ppe_tracks,
    primary_zone_name,
    resolve_polygon,
)
from tracking_utils import associate_violation_to_person, infer_missing_ppe


def convert_to_h264(input_video: Path, output_video: Path) -> bool:
    """Convert an MP4 file to browser-friendly H.264 using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            print("Warning: ffmpeg not found; skipping H.264 conversion.")
            return False

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_video),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_video),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"Warning: ffmpeg failed ({proc.returncode}): {proc.stderr[-300:]}")
        return False
    return True


def _draw_zones(frame: np.ndarray, zones: Sequence[Dict], width: int, height: int) -> None:
    for z in zones:
        pts = np.array(resolve_polygon(z, width, height), dtype=np.int32)
        color = (0, 0, 255) if z.get("restricted", False) else (255, 200, 0)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
        if len(pts) > 0:
            label = f"{z.get('name', 'zone')}{' [RESTRICTED]' if z.get('restricted') else ''}"
            cv2.putText(
                frame,
                label,
                (int(pts[0][0]) + 4, max(20, int(pts[0][1]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )


def _split_detections(boxes, names: Dict[int, str]) -> Tuple[List[Dict], List[Dict], List[Dict], List[Tuple]]:
    if boxes is None or boxes.id is None:
        return [], [], [], []

    coordinates = boxes.xyxy.cpu().tolist()
    class_ids = boxes.cls.int().cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    track_ids = boxes.id.int().cpu().tolist()

    persons: List[Dict] = []
    forklifts: List[Dict] = []
    ppe_positives: List[Dict] = []
    explicit_violations: List[Tuple] = []

    for i, cid in enumerate(class_ids):
        cls_name = names[cid]
        lower = cls_name.lower()
        if lower == "person":
            persons.append(
                {"track_id": track_ids[i], "box": coordinates[i], "confidence": confidences[i]}
            )
        elif lower == "forklift":
            forklifts.append(
                {"track_id": track_ids[i], "box": coordinates[i], "confidence": confidences[i]}
            )
        elif lower.startswith("no_"):
            explicit_violations.append((cls_name, coordinates[i], confidences[i]))
        else:
            ppe_positives.append(
                {"class_name": cls_name, "box": coordinates[i], "confidence": confidences[i]}
            )

    return persons, forklifts, ppe_positives, explicit_violations


def extract_frame_violations(
    boxes,
    names: Dict[int, str],
    margin: float = 0.10,
    geometric_ppe: bool = False,
    zones: Sequence[Dict] = (),
    frame_width: int = 1,
    frame_height: int = 1,
    forklift_proximity: bool = False,
    proximity_ratio: float = 1.5,
) -> List[Dict]:
    """Extract person-associated PPE violations, zone intrusions, and forklift alerts."""
    persons, forklifts, ppe_positives, explicit_violations = _split_detections(boxes, names)
    if not persons and not explicit_violations:
        return []

    person_map = {p["track_id"]: p["box"] for p in persons}
    records: List[Dict] = []
    existing_keys = set()

    for cls_name, vbox, conf in explicit_violations:
        tid, status = associate_violation_to_person(vbox, persons, margin=margin)
        if tid is not None:
            existing_keys.add((tid, cls_name.lower()))
        zone_ref = person_map.get(tid, vbox)
        records.append(
            {
                "track_id": "" if tid is None else tid,
                "violation": cls_name,
                "confidence": round(float(conf), 3),
                "box": tuple(int(v) for v in vbox),
                "zone": primary_zone_name(zone_ref, zones, frame_width, frame_height),
                "association_status": status,
            }
        )

    if geometric_ppe:
        inferred = infer_missing_ppe(
            persons=persons,
            ppe_detections=ppe_positives,
            existing_violations=existing_keys,
        )
        for item in inferred:
            zone_ref = person_map.get(item["track_id"], item["box"])
            records.append(
                {
                    "track_id": item["track_id"],
                    "violation": item["violation"],
                    "confidence": item["confidence"],
                    "box": tuple(int(v) for v in item["box"]),
                    "zone": primary_zone_name(zone_ref, zones, frame_width, frame_height),
                    "association_status": item["association_status"],
                }
            )

    if zones:
        records.extend(check_zone_intrusions(persons, zones, frame_width, frame_height))

    if forklift_proximity:
        records.extend(
            check_forklift_proximity(
                persons=persons,
                forklifts=forklifts,
                proximity_ratio=proximity_ratio,
                zones=zones,
                frame_width=frame_width,
                frame_height=frame_height,
            )
        )

    return records


def run_pipeline(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    device = resolve_device(args.device)
    zones = load_zones(args.zones) if args.zones else []

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_video = args.output_dir / RAW_VIDEO_NAME
    h264_video = args.output_dir / H264_VIDEO_NAME
    fall_csv = args.output_dir / "fall_detection_log.csv"
    violation_csv = args.violation_csv

    print(f"Loading YOLO PPE model ({args.yolo_model}) on {device}...")
    yolo_model = YOLO(str(args.yolo_model))

    pose_model = None
    pose_fall: Optional[PoseFallDetector] = None
    lstm_fall = None
    if args.fall_mode == "pose":
        print(f"Loading YOLO-Pose model ({args.pose_model}) on {device}...")
        pose_model = YOLO(str(args.pose_model))
        pose_fall = PoseFallDetector()
    elif args.fall_mode == "lstm":
        from fall_detector import FallDetector

        lstm_fall = FallDetector(checkpoint_path=args.fall_checkpoint, device=device)

    video = cv2.VideoCapture(str(args.video))
    if not video.isOpened():
        raise RuntimeError(f"Could not open input video: {args.video}")

    fps = video.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frame_buffer = deque(maxlen=SEQUENCE_LENGTH)
    frame_count = 0
    window_count = 0
    fall_events = 0
    unassigned_count = 0
    proximity_alerts = 0
    zone_intrusions = 0
    fall_active_lstm = False
    unified_id_by_pose: Dict[int, str] = {}

    with (
        open(fall_csv, "w", newline="") as f_fall,
        open(violation_csv, "w", newline="") as f_viol,
    ):
        fall_writer = csv.writer(f_fall)
        fall_writer.writerow(
            [
                "window_number",
                "start_frame",
                "end_frame",
                "timestamp",
                "track_id",
                "zone",
                "prediction",
                "normal_probability",
                "fall_probability",
                "event_status",
            ]
        )

        viol_writer = csv.writer(f_viol)
        viol_writer.writerow(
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

        print("\nStarting single-pass video processing...\n")
        while True:
            ret, frame = video.read()
            if not ret:
                break

            frame_count += 1
            timestamp = (frame_count - 1) / fps

            # 1. PPE / Person / Forklift detection + ByteTrack (single pass).
            ppe_results = yolo_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                device=device,
                verbose=False,
            )
            annotated = ppe_results[0].plot()
            if zones:
                _draw_zones(annotated, zones, width, height)

            ppe_persons, _, _, _ = _split_detections(ppe_results[0].boxes, yolo_model.names)
            records = extract_frame_violations(
                ppe_results[0].boxes,
                yolo_model.names,
                margin=args.box_margin,
                geometric_ppe=args.geometric_ppe,
                zones=zones,
                frame_width=width,
                frame_height=height,
                forklift_proximity=args.forklift_proximity,
                proximity_ratio=args.proximity_ratio,
            )
            for rec in records:
                if rec["association_status"] == "unassigned":
                    unassigned_count += 1
                if rec["violation"] == "forklift_proximity":
                    proximity_alerts += 1
                    p_pt = tuple(int(v) for v in ground_point(rec["box"]))
                    f_pt = tuple(int(v) for v in ground_point(rec["forklift_box"]))
                    cv2.line(annotated, p_pt, f_pt, (0, 0, 255), 2)
                    mid = ((p_pt[0] + f_pt[0]) // 2, (p_pt[1] + f_pt[1]) // 2)
                    cv2.putText(
                        annotated,
                        f"PROXIMITY ID {rec['track_id']}",
                        mid,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )
                elif rec["violation"] == "zone_intrusion":
                    zone_intrusions += 1
                    x1, y1, _, _ = rec["box"]
                    cv2.putText(
                        annotated,
                        f"INTRUSION: {rec['zone']}",
                        (x1, max(25, y1 - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

                x1, y1, x2, y2 = rec["box"]
                viol_writer.writerow(
                    [
                        frame_count,
                        round(timestamp, 2),
                        rec["track_id"],
                        rec["violation"],
                        rec["confidence"],
                        x1,
                        y1,
                        x2,
                        y2,
                        rec["zone"],
                        rec["association_status"],
                    ]
                )

            # 2. Fall detection (with unified Pose->PPE worker ID matching).
            if args.fall_mode == "pose" and pose_model is not None and pose_fall is not None:
                pose_results = pose_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    device=device,
                    verbose=False,
                )
                seen_ids = []
                p_boxes = pose_results[0].boxes
                p_kpts = pose_results[0].keypoints
                if p_boxes is not None and p_boxes.id is not None and p_kpts is not None:
                    coords = p_boxes.xyxy.cpu().tolist()
                    tids = p_boxes.id.int().cpu().tolist()
                    kpts_data = p_kpts.data.cpu().numpy()

                    id_map = match_pose_to_ppe_tracks(list(zip(tids, coords)), ppe_persons)
                    unified_id_by_pose.update(id_map)

                    for bbox, pose_tid, kpts in zip(coords, tids, kpts_data):
                        seen_ids.append(pose_tid)
                        unified_id = id_map.get(pose_tid, f"pose:{pose_tid}")
                        zone_name = primary_zone_name(bbox, zones, width, height)
                        res = pose_fall.update(pose_tid, timestamp, bbox, kpts)
                        if res["event_status"] == "new_fall_event":
                            fall_events += 1
                        if res["event_status"] != "none" or frame_count % STRIDE == 0:
                            window_count += 1
                            fall_writer.writerow(
                                [
                                    window_count,
                                    frame_count,
                                    frame_count,
                                    res["timestamp"],
                                    unified_id,
                                    zone_name,
                                    res["prediction"],
                                    res["normal_probability"],
                                    res["fall_probability"],
                                    res["event_status"],
                                ]
                            )
                        if res["prediction"] == "Fall":
                            x1, y1, x2, y2 = (int(v) for v in bbox)
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                            cv2.putText(
                                annotated,
                                f"FALL ID {unified_id} ({res['torso_angle_deg']} deg)",
                                (x1, max(25, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 0, 255),
                                2,
                            )

                for ended in pose_fall.close_missing_tracks(seen_ids, timestamp):
                    window_count += 1
                    unified_id = unified_id_by_pose.get(
                        ended["track_id"], f"pose:{ended['track_id']}"
                    )
                    fall_writer.writerow(
                        [
                            window_count,
                            frame_count,
                            frame_count,
                            ended["timestamp"],
                            unified_id,
                            "unknown",
                            ended["prediction"],
                            ended["normal_probability"],
                            ended["fall_probability"],
                            ended["event_status"],
                        ]
                    )

            elif args.fall_mode == "lstm" and lstm_fall is not None:
                resized = cv2.resize(frame, (224, 224))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                frame_buffer.append(rgb)
                if (
                    len(frame_buffer) == SEQUENCE_LENGTH
                    and (frame_count - SEQUENCE_LENGTH) % STRIDE == 0
                ):
                    window_count += 1
                    result = lstm_fall.predict(np.array(frame_buffer, dtype=np.uint8))
                    fall_prob = result["fall_probability"]
                    normal_prob = result["normal_probability"]
                    prediction = result["prediction"]

                    event_status = "none"
                    if fall_prob >= args.fall_threshold:
                        if not fall_active_lstm:
                            fall_events += 1
                            event_status = "new_fall_event"
                        else:
                            event_status = "continuing_fall"
                        fall_active_lstm = True
                    else:
                        if fall_active_lstm:
                            event_status = "fall_event_ended"
                        fall_active_lstm = False

                    fall_writer.writerow(
                        [
                            window_count,
                            frame_count - SEQUENCE_LENGTH + 1,
                            frame_count,
                            round(timestamp, 2),
                            "unknown",
                            "unknown",
                            prediction,
                            round(normal_prob, 6),
                            round(fall_prob, 6),
                            event_status,
                        ]
                    )

                    color = (0, 0, 255) if fall_prob >= args.fall_threshold else (0, 255, 0)
                    cv2.putText(
                        annotated,
                        f"Fall: {fall_prob:.3f} ({prediction})",
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        color,
                        2,
                    )

            writer.write(annotated)
            if frame_count % 50 == 0:
                print(
                    f"Processed {frame_count}/{total_frames} frames | "
                    f"Falls: {fall_events} | Unassigned PPE: {unassigned_count} | "
                    f"Proximity: {proximity_alerts} | Intrusions: {zone_intrusions}"
                )

    video.release()
    writer.release()

    if not args.no_h264:
        print(f"Converting {output_video.name} -> {h264_video.name}...")
        convert_to_h264(output_video, h264_video)

    print("\nProcessing completed!")
    print(
        f"Frames: {frame_count} | Falls: {fall_events} | Unassigned PPE: {unassigned_count} | "
        f"Proximity: {proximity_alerts} | Intrusions: {zone_intrusions}"
    )
    print(f"Fall log:      {fall_csv}")
    print(f"Violation log: {violation_csv}")
    print(f"Video output:  {output_video}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run integrated PPE, fall, zone, and forklift proximity detection."
    )
    parser.add_argument("--video", type=Path, default=Path("construction_test.mp4"))
    parser.add_argument("--yolo-model", type=Path, default=DEFAULT_YOLO_MODEL)
    parser.add_argument("--pose-model", default=DEFAULT_POSE_MODEL)
    parser.add_argument("--fall-mode", choices=("pose", "lstm", "none"), default="pose")
    parser.add_argument("--fall-checkpoint", type=Path, default=DEFAULT_FALL_CHECKPOINT)
    parser.add_argument("--fall-threshold", type=float, default=DEFAULT_FALL_THRESHOLD)
    parser.add_argument("--box-margin", type=float, default=0.10)
    parser.add_argument(
        "--geometric-ppe",
        action="store_true",
        help="Also flag tracked persons missing overlapping helmet/vest boxes.",
    )
    parser.add_argument(
        "--zones",
        type=Path,
        default=None,
        help="Optional JSON file defining polygon camera zones (see zones.example.json).",
    )
    parser.add_argument(
        "--forklift-proximity",
        action="store_true",
        help="Flag workers standing too close to detected forklifts.",
    )
    parser.add_argument(
        "--proximity-ratio",
        type=float,
        default=1.5,
        help="Max allowed distance / max(forklift_h, person_h) before alerting.",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--violation-csv", type=Path, default=VIOLATION_LOG_CSV)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-h264", action="store_true")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
