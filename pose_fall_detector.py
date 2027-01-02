"""Per-worker pose-based fall detector using tracked body keypoints.

Replaces full-frame ResNet18+LSTM scene classification with interpretable,
worker-level geometry and temporal persistence checks so multiple workers,
background motion, and brief bending do not flood the reviewer with false alarms.
"""
from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

# COCO-17 keypoint indices (used by YOLO-Pose).
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12


@dataclass
class TrackObservation:
    timestamp: float
    torso_angle_deg: float
    hip_y: float
    height: float
    aspect_ratio: float
    has_torso_keypoints: bool


def compute_torso_angle_deg(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> Optional[float]:
    """Return torso tilt angle from vertical in degrees (0=upright, 90=horizontal).

    ``keypoints`` has shape ``(17, 3)`` with columns ``(x, y, confidence)``.
    """
    kp = np.asarray(keypoints, dtype=float)
    if kp.shape[0] < 13 or kp.shape[1] < 2:
        return None

    has_conf = kp.shape[1] >= 3

    def valid(idx: int) -> bool:
        return (kp[idx, 2] >= conf_threshold) if has_conf else True

    shoulders = [kp[i, :2] for i in (LEFT_SHOULDER, RIGHT_SHOULDER) if valid(i)]
    hips = [kp[i, :2] for i in (LEFT_HIP, RIGHT_HIP) if valid(i)]
    if not shoulders or not hips:
        return None

    shoulder_mid = np.mean(shoulders, axis=0)
    hip_mid = np.mean(hips, axis=0)
    dx = abs(float(shoulder_mid[0] - hip_mid[0]))
    dy = abs(float(hip_mid[1] - shoulder_mid[1]))
    if dx == 0.0 and dy == 0.0:
        return None
    return math.degrees(math.atan2(dx, dy))


def compute_hip_y(
    keypoints: np.ndarray,
    fallback_box: Sequence[float],
    conf_threshold: float = 0.3,
) -> float:
    kp = np.asarray(keypoints, dtype=float)
    has_conf = kp.ndim == 2 and kp.shape[1] >= 3
    hips = []
    if kp.ndim == 2 and kp.shape[0] >= 13:
        for i in (LEFT_HIP, RIGHT_HIP):
            if (not has_conf) or kp[i, 2] >= conf_threshold:
                hips.append(float(kp[i, 1]))
    if hips:
        return sum(hips) / len(hips)
    return float(fallback_box[1] + fallback_box[3]) / 2.0


class PoseFallDetector:
    """Tracks per-worker posture over time and emits deduplicated fall events."""

    def __init__(
        self,
        angle_threshold_deg: float = 55.0,
        aspect_threshold: float = 1.1,
        drop_ratio_threshold: float = 0.25,
        min_hold_seconds: float = 0.6,
        window_seconds: float = 2.0,
        kp_conf_threshold: float = 0.3,
        grace_frames: int = 3,
    ):
        self.angle_threshold_deg = angle_threshold_deg
        self.aspect_threshold = aspect_threshold
        self.drop_ratio_threshold = drop_ratio_threshold
        self.min_hold_seconds = min_hold_seconds
        self.window_seconds = window_seconds
        self.kp_conf_threshold = kp_conf_threshold
        self.grace_frames = grace_frames

        self.history: Dict[int, Deque[TrackObservation]] = {}
        self.fall_start: Dict[int, float] = {}
        self.fall_active: Dict[int, bool] = {}
        self.miss_streak: Dict[int, int] = {}

    def _is_horizontal(self, obs: TrackObservation) -> bool:
        # When torso keypoints are visible, trust torso angle alone so a wide
        # bounding box (e.g. crouching worker holding tools or overlapping boxes)
        # cannot trigger a fall while the torso is upright.
        if obs.has_torso_keypoints:
            return obs.torso_angle_deg >= self.angle_threshold_deg
        return obs.aspect_ratio >= self.aspect_threshold

    def _had_recent_drop(self, hist: Deque[TrackObservation], current: TrackObservation) -> bool:
        if len(hist) < 2:
            return False
        earliest = hist[0]
        ref_height = max(earliest.height, current.height, 1.0)
        # In image coordinates, larger y means lower (closer to the floor).
        return (current.hip_y - earliest.hip_y) / ref_height >= self.drop_ratio_threshold

    def update(
        self,
        track_id: int,
        timestamp: float,
        bbox: Sequence[float],
        keypoints: np.ndarray,
    ) -> Dict:
        """Update state for one tracked worker and return fall status dict."""
        x1, y1, x2, y2 = bbox
        width = max(0.0, float(x2 - x1))
        height = max(1.0, float(y2 - y1))
        aspect = width / height

        angle = compute_torso_angle_deg(keypoints, self.kp_conf_threshold)
        has_torso_kpts = angle is not None
        if not has_torso_kpts:
            # Fallback to bounding-box tilt proxy only when keypoints are occluded.
            angle = 75.0 if aspect >= self.aspect_threshold else 0.0
        hip_y = compute_hip_y(keypoints, bbox, self.kp_conf_threshold)

        obs = TrackObservation(
            timestamp=float(timestamp),
            torso_angle_deg=angle,
            hip_y=hip_y,
            height=height,
            aspect_ratio=aspect,
            has_torso_keypoints=has_torso_kpts,
        )

        hist = self.history.setdefault(track_id, deque())
        hist.append(obs)
        while hist and (timestamp - hist[0].timestamp) > self.window_seconds:
            hist.popleft()

        horizontal = self._is_horizontal(obs)
        dropped = self._had_recent_drop(hist, obs)

        # Heuristic fall score (0..1) combining tilt and aspect ratio — NOT a calibrated probability.
        angle_score = min(1.0, obs.torso_angle_deg / 90.0)
        aspect_score = min(1.0, obs.aspect_ratio / max(self.aspect_threshold, 1e-3))
        score = round(0.6 * angle_score + 0.4 * min(1.0, aspect_score), 4)

        active = self.fall_active.get(track_id, False)
        event_status = "none"

        if horizontal and (dropped or active or track_id in self.fall_start):
            self.miss_streak[track_id] = 0
            start_t = self.fall_start.setdefault(track_id, timestamp)
            if (timestamp - start_t) >= self.min_hold_seconds:
                if not active:
                    event_status = "new_fall_event"
                    self.fall_active[track_id] = True
                else:
                    event_status = "continuing_fall"
        else:
            misses = self.miss_streak.get(track_id, 0) + 1
            self.miss_streak[track_id] = misses
            if misses > self.grace_frames:
                self.fall_start.pop(track_id, None)
                self.miss_streak.pop(track_id, None)
                if active:
                    event_status = "fall_event_ended"
                    self.fall_active[track_id] = False
            elif active:
                event_status = "continuing_fall"

        prediction = "Fall" if self.fall_active.get(track_id, False) else "Normal"
        return {
            "track_id": track_id,
            "timestamp": round(float(timestamp), 2),
            "prediction": prediction,
            "fall_score": score if horizontal else round(score * 0.2, 4),
            "torso_angle_deg": round(obs.torso_angle_deg, 1),
            "aspect_ratio": round(obs.aspect_ratio, 2),
            "has_torso_keypoints": has_torso_kpts,
            "event_status": event_status,
        }

    def close_missing_tracks(self, seen_track_ids: Sequence[int], timestamp: float) -> List[Dict]:
        """End any active fall event for tracks no longer present in the frame."""
        seen = set(seen_track_ids)
        events = []
        for tid in list(self.fall_active.keys()):
            if tid not in seen and self.fall_active[tid]:
                self.fall_active[tid] = False
                self.fall_start.pop(tid, None)
                self.miss_streak.pop(tid, None)
                events.append(
                    {
                        "track_id": tid,
                        "timestamp": round(float(timestamp), 2),
                        "prediction": "Normal",
                        "fall_score": 0.0,
                        "event_status": "fall_event_ended",
                    }
                )
        return events
