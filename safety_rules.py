"""Multi-hazard spatial safety rules: unified track IDs, zones, and forklift proximity.

Pure Python/NumPy so rules are fast, interpretable, and unit-testable without
loading YOLO or PyTorch.
"""
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

Box = Sequence[float]
Point = Tuple[float, float]


def box_iou(a: Box, b: Box) -> float:
    """Compute Intersection-over-Union (IoU) between two ``(x1, y1, x2, y2)`` boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def ground_point(box: Box) -> Point:
    """Bottom-center of a bounding box (best 2D proxy for feet/wheels on the floor)."""
    return ((box[0] + box[2]) / 2.0, float(box[3]))


def match_pose_to_ppe_tracks(
    pose_boxes: Sequence[Tuple[int, Box]],
    ppe_persons: Sequence[Dict],
    iou_threshold: float = 0.30,
) -> Dict[int, str]:
    """Map each YOLO-Pose ``track_id`` to a unified worker ID matching PPE persons.

    Uses greedy one-to-one IoU matching (highest IoU first). Unmatched pose
    tracks get a prefixed ID (``pose:<id>``) so they never collide with PPE
    numeric track IDs.
    """
    candidates = []
    for p_idx, (pose_tid, pbox) in enumerate(pose_boxes):
        for w_idx, person in enumerate(ppe_persons):
            iou = box_iou(pbox, person["box"])
            if iou >= iou_threshold:
                candidates.append((-iou, p_idx, w_idx, pose_tid, str(person["track_id"])))
    candidates.sort()

    used_pose = set()
    used_ppe = set()
    mapping: Dict[int, str] = {}
    for _, p_idx, w_idx, pose_tid, ppe_tid in candidates:
        if p_idx in used_pose or w_idx in used_ppe:
            continue
        used_pose.add(p_idx)
        used_ppe.add(w_idx)
        mapping[pose_tid] = ppe_tid

    for pose_tid, _ in pose_boxes:
        if pose_tid not in mapping:
            mapping[pose_tid] = f"pose:{pose_tid}"
    return mapping


def point_in_polygon(point: Point, polygon: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon check (works for convex and concave polygons)."""
    x, y = point
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def load_zones(path: Optional[Union[str, Path]]) -> List[Dict]:
    """Load camera polygon zone definitions from a JSON file.

    Each zone entry has ``name`` (str), ``polygon`` (list of ``[x, y]`` points),
    optional ``normalized`` (bool, default True for ``[0..1]`` coordinates), and
    optional ``restricted`` (bool, default False).
    """
    if path is None:
        return []
    zone_path = Path(path)
    if not zone_path.exists():
        raise FileNotFoundError(f"Zones file not found: {zone_path}")
    with open(zone_path, "r") as f:
        data = json.load(f)
    return data.get("zones", []) if isinstance(data, dict) else list(data)


def resolve_polygon(
    zone: Dict,
    frame_width: int,
    frame_height: int,
) -> List[Point]:
    """Convert normalized ``[0..1]`` zone coordinates to pixel coordinates."""
    pts = zone["polygon"]
    if zone.get("normalized", True):
        return [(float(x) * frame_width, float(y) * frame_height) for x, y in pts]
    return [(float(x), float(y)) for x, y in pts]


def find_zones_for_box(
    box: Box,
    zones: Sequence[Dict],
    frame_width: int,
    frame_height: int,
) -> List[Dict]:
    """Return all zones whose polygon contains the box's ground point."""
    gp = ground_point(box)
    return [
        zone
        for zone in zones
        if point_in_polygon(gp, resolve_polygon(zone, frame_width, frame_height))
    ]


def primary_zone_name(
    box: Box,
    zones: Sequence[Dict],
    frame_width: int,
    frame_height: int,
) -> str:
    """Return the first matching zone name (restricted zones take priority), or 'unknown'."""
    if not zones:
        return "unknown"
    hits = find_zones_for_box(box, zones, frame_width, frame_height)
    if not hits:
        return "general"
    hits.sort(key=lambda z: (not z.get("restricted", False), z.get("name", "")))
    return str(hits[0].get("name", "unknown"))


def check_zone_intrusions(
    persons: Sequence[Dict],
    zones: Sequence[Dict],
    frame_width: int,
    frame_height: int,
) -> List[Dict]:
    """Flag any tracked worker standing inside a zone marked ``restricted: true``."""
    intrusions: List[Dict] = []
    if not zones:
        return intrusions
    for person in persons:
        hits = [
            z
            for z in find_zones_for_box(person["box"], zones, frame_width, frame_height)
            if z.get("restricted", False)
        ]
        for z in hits:
            intrusions.append(
                {
                    "track_id": person["track_id"],
                    "violation": "zone_intrusion",
                    "confidence": round(float(person.get("confidence", 0.9)), 3),
                    "box": tuple(int(v) for v in person["box"]),
                    "zone": str(z.get("name", "restricted")),
                    "association_status": "zone_rule",
                }
            )
    return intrusions


def check_forklift_proximity(
    persons: Sequence[Dict],
    forklifts: Sequence[Dict],
    proximity_ratio: float = 1.5,
    zones: Sequence[Dict] = (),
    frame_width: int = 1,
    frame_height: int = 1,
) -> List[Dict]:
    """Flag workers whose ground point is too close to a detected forklift.

    Uses a scale-invariant pixel threshold:
    ``distance <= proximity_ratio * max(forklift_height, person_height)``.
    """
    alerts: List[Dict] = []
    if not forklifts or not persons:
        return alerts

    for person in persons:
        pbox = person["box"]
        px, py = ground_point(pbox)
        p_h = max(1.0, pbox[3] - pbox[1])

        closest = None
        for fk in forklifts:
            fbox = fk["box"]
            fx, fy = ground_point(fbox)
            f_h = max(1.0, fbox[3] - fbox[1])
            threshold = proximity_ratio * max(f_h, p_h)
            dist = math.hypot(px - fx, py - fy)
            if dist <= threshold:
                score = round(max(0.5, min(0.99, 1.0 - (dist / (threshold * 1.25)))), 3)
                if closest is None or dist < closest["distance_px"]:
                    closest = {
                        "track_id": person["track_id"],
                        "violation": "forklift_proximity",
                        "confidence": score,
                        "box": tuple(int(v) for v in pbox),
                        "forklift_box": tuple(int(v) for v in fbox),
                        "distance_px": round(dist, 1),
                        "zone": primary_zone_name(pbox, zones, frame_width, frame_height),
                        "association_status": "proximity_rule",
                    }
        if closest is not None:
            alerts.append(closest)
    return alerts
