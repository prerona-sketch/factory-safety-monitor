"""Reusable PPE-to-worker association and geometric missing-PPE helpers."""
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Box = Sequence[float]

# Expected vertical region (top_frac, bottom_frac) of a person bbox for each PPE item.
PPE_REGIONS: Dict[str, Tuple[float, float]] = {
    "helmet": (0.0, 0.40),
    "goggles": (0.0, 0.35),
    "vest": (0.20, 0.70),
}


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersection_area(a: Box, b: Box) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def expand_box(box: Box, margin: float) -> Tuple[float, float, float, float]:
    """Expand a box proportionally on all sides."""
    x1, y1, x2, y2 = box
    dw = (x2 - x1) * margin
    dh = (y2 - y1) * margin
    return (x1 - dw, y1 - dh, x2 + dw, y2 + dh)


def point_in_box(px: float, py: float, box: Box) -> bool:
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]


def associate_violation_to_person(
    violation_box: Box,
    persons: Sequence[Dict],
    margin: float = 0.10,
) -> Tuple[Optional[int], str]:
    """Match a PPE violation box to a tracked person.

    1. First checks strict center-in-box membership, choosing the smallest
       containing person box (handles foreground person inside background box).
    2. If none strictly contains the center (e.g., an outstretched ungloved hand
       or clipped head edge), expands each person box by ``margin`` and picks
       the candidate with the highest overlap ratio with the violation box
       (breaking ties by smallest person area).
    """
    vx1, vy1, vx2, vy2 = violation_box
    cx = (vx1 + vx2) / 2.0
    cy = (vy1 + vy2) / 2.0

    strict_matches = []
    for person in persons:
        pbox = person["box"]
        if point_in_box(cx, cy, pbox):
            strict_matches.append((box_area(pbox), person["track_id"]))

    if strict_matches:
        strict_matches.sort()
        return strict_matches[0][1], "assigned"

    v_area = box_area(violation_box)
    fallback_matches = []
    for person in persons:
        pbox = person["box"]
        expanded = expand_box(pbox, margin)
        overlap = intersection_area(violation_box, expanded)
        if point_in_box(cx, cy, expanded) or overlap > 0.0:
            ratio = overlap / v_area if v_area > 0 else 0.0
            fallback_matches.append((-ratio, box_area(pbox), person["track_id"]))

    if fallback_matches:
        fallback_matches.sort()
        return fallback_matches[0][2], "assigned_margin"

    return None, "unassigned"


def person_region_box(person_box: Box, item: str) -> Tuple[float, float, float, float]:
    """Return the sub-box of a person where a PPE item is expected."""
    x1, y1, x2, y2 = person_box
    top_f, bot_f = PPE_REGIONS.get(item, (0.0, 1.0))
    h = y2 - y1
    return (x1, y1 + top_f * h, x2, y1 + bot_f * h)


def infer_missing_ppe(
    persons: Sequence[Dict],
    ppe_detections: Sequence[Dict],
    existing_violations: Iterable[Tuple[Optional[int], str]] = (),
    required_items: Sequence[str] = ("helmet", "vest"),
    min_person_height: float = 80.0,
    min_overlap_ratio: float = 0.05,
) -> List[Dict]:
    """Infer missing PPE when a tracked person lacks an overlapping positive box.

    Avoids duplicating any violation already explicitly reported as ``no_<item>``
    for the same ``track_id`` in the same frame.
    """
    existing = set(existing_violations)
    inferred: List[Dict] = []

    for person in persons:
        tid = person["track_id"]
        pbox = person["box"]
        if (pbox[3] - pbox[1]) < min_person_height:
            continue

        for item in required_items:
            viol_name = f"no_{item}"
            if (tid, viol_name) in existing:
                continue

            region = person_region_box(pbox, item)
            found = False
            for det in ppe_detections:
                if det["class_name"].lower() != item:
                    continue
                d_area = box_area(det["box"])
                if d_area <= 0:
                    continue
                overlap = intersection_area(det["box"], region) / d_area
                if overlap >= min_overlap_ratio:
                    found = True
                    break

            if not found:
                inferred.append(
                    {
                        "track_id": tid,
                        "violation": viol_name,
                        "confidence": round(float(person.get("confidence", 0.5)), 3),
                        "box": tuple(region),
                        "association_status": "inferred_missing",
                    }
                )

    return inferred
