"""Unit and pipeline tests for Factory Safety Monitor."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from add_ppe import append_ppe_incidents
from incidents import build_fall_incidents
from pose_fall_detector import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    PoseFallDetector,
)
from review import (
    apply_reviews,
    compute_repeat_hazards,
    incident_key,
    review,
)
from safety_rules import (
    check_forklift_proximity,
    check_zone_intrusions,
    match_pose_to_ppe_tracks,
    point_in_polygon,
    primary_zone_name,
)
from split import split_dataset
from tracked_incidents import group_ppe_violations
from tracking_utils import associate_violation_to_person, infer_missing_ppe
from triage_graph import load_escalations, resume_triage, review_with_triage, start_triage


def _make_keypoints(shoulder_xy, hip_xy, conf=0.9):
    kp = np.zeros((17, 3), dtype=float)
    kp[LEFT_SHOULDER] = [shoulder_xy[0] - 5, shoulder_xy[1], conf]
    kp[RIGHT_SHOULDER] = [shoulder_xy[0] + 5, shoulder_xy[1], conf]
    kp[LEFT_HIP] = [hip_xy[0] - 5, hip_xy[1], conf]
    kp[RIGHT_HIP] = [hip_xy[0] + 5, hip_xy[1], conf]
    return kp


def test_incident_grouping_and_flicker_filter(tmp_path):
    fall_log = tmp_path / "fall_detection_log.csv"
    fall_log.write_text(
        "timestamp,track_id,fall_probability,event_status\n"
        "1,10,0.95,new_fall_event\n"
        "2,10,0.99,continuing_fall\n"
        "3,10,0.20,fall_event_ended\n"
        "4,11,0.93,new_fall_event\n"
    )
    ppe_report = tmp_path / "tracked_incident_report.csv"
    ppe_report.write_text(
        "incident_id,track_id,violation,start_time,end_time,detection_count,max_confidence\n"
        "1,1,no_gloves,0,4,5,0.8\n"
        "2,2,no_helmet,5,5,4,0.6\n"
    )
    incidents_csv = tmp_path / "incidents.csv"

    build_fall_incidents(fall_log, incidents_csv)
    append_ppe_incidents(incidents_csv, ppe_report, min_detections=5)

    df = pd.read_csv(incidents_csv)
    assert list(df["type"]) == ["fall_candidate", "fall_candidate", "no_gloves"]
    assert list(df["track_id"].astype(str)) == ["10", "11", "1"]
    assert df.loc[0, "confidence"] == 0.99
    assert df.loc[0, "end_time"] == 2.0


def test_concurrent_falls_tracked_independently(tmp_path):
    fall_log = tmp_path / "fall_detection_log.csv"
    fall_log.write_text(
        "timestamp,track_id,fall_probability,event_status\n"
        "1.0,1,0.85,new_fall_event\n"
        "1.5,2,0.88,new_fall_event\n"
        "2.0,1,0.92,continuing_fall\n"
        "2.5,1,0.10,fall_event_ended\n"
        "3.0,2,0.95,continuing_fall\n"
        "3.5,2,0.05,fall_event_ended\n"
    )
    out = tmp_path / "incidents.csv"
    records = build_fall_incidents(fall_log, out)
    assert len(records) == 2
    assert (records[0]["track_id"], records[0]["confidence"]) == ("1", 0.92)
    assert (records[1]["track_id"], records[1]["confidence"]) == ("2", 0.95)


def test_ppe_grouping_preserves_unassigned(tmp_path):
    log = tmp_path / "tracked_violation_log.csv"
    log.write_text(
        "frame_number,timestamp,track_id,violation,confidence\n"
        "1,0.0,,no_gloves,0.6\n"
        "2,0.5,,no_gloves,0.8\n"
        "3,3.0,,no_gloves,0.7\n"
    )
    out = tmp_path / "report.csv"
    count = group_ppe_violations(log, out, time_gap=1.0)
    assert count == 2
    df = pd.read_csv(out)
    assert list(df["track_id"]) == ["unassigned", "unassigned"]
    assert list(df["detection_count"]) == [2, 1]


def test_associate_violation_to_person():
    persons = [
        {"track_id": 1, "box": (0, 0, 300, 300)},     # larger background box
        {"track_id": 2, "box": (50, 50, 150, 250)},   # smaller foreground box
    ]
    # Center inside both -> picks smallest containing box (id=2).
    assert associate_violation_to_person((80, 80, 120, 120), persons) == (2, "assigned")
    # Slightly outside right edge (outstretched hand) -> margin fallback picks id=1.
    assert associate_violation_to_person((295, 100, 325, 130), persons, margin=0.15) == (
        1,
        "assigned_margin",
    )
    # Far away -> unassigned.
    assert associate_violation_to_person((800, 800, 840, 840), persons) == (
        None,
        "unassigned",
    )


def test_infer_missing_ppe_avoids_duplicates_and_small_boxes():
    persons = [
        {"track_id": 1, "box": (0, 0, 100, 200), "confidence": 0.9},   # wearing helmet, missing vest
        {"track_id": 2, "box": (200, 0, 300, 200), "confidence": 0.85}, # missing helmet & vest (no_helmet already flagged)
        {"track_id": 3, "box": (400, 0, 420, 40), "confidence": 0.9},   # too small -> skipped
    ]
    positives = [
        {"class_name": "helmet", "box": (20, 5, 80, 50), "confidence": 0.9},
    ]
    inferred = infer_missing_ppe(
        persons,
        positives,
        existing_violations=[(2, "no_helmet")],
        required_items=("helmet", "vest"),
        min_person_height=80,
    )
    pairs = {(item["track_id"], item["violation"]) for item in inferred}
    assert pairs == {(1, "no_vest"), (2, "no_vest")}


def test_pose_fall_detector_distinguishes_bend_from_fall():
    det = PoseFallDetector(min_hold_seconds=0.6, window_seconds=2.0)

    # Normal standing frames.
    standing_kp = _make_keypoints((100, 100), (100, 170))
    for t in (0.0, 0.2, 0.4):
        res = det.update(1, t, (70, 50, 130, 250), standing_kp)
        assert res["event_status"] == "none"

    # Brief horizontal bend (< 0.6 s) followed by standing back up -> no alert.
    horiz_kp = _make_keypoints((140, 220), (80, 225))
    assert det.update(1, 0.6, (50, 190, 210, 260), horiz_kp)["event_status"] == "none"
    assert det.update(1, 0.9, (50, 190, 210, 260), horiz_kp)["event_status"] == "none"
    assert det.update(1, 1.1, (70, 50, 130, 250), standing_kp)["event_status"] == "none"

    # Sustained drop + horizontal posture >= 0.6 s -> triggers and closes cleanly.
    assert det.update(2, 0.0, (70, 50, 130, 250), standing_kp)["event_status"] == "none"
    assert det.update(2, 0.2, (50, 190, 210, 260), horiz_kp)["event_status"] == "none"
    assert det.update(2, 0.6, (50, 190, 210, 260), horiz_kp)["event_status"] == "none"
    assert det.update(2, 0.9, (50, 190, 210, 260), horiz_kp)["event_status"] == "new_fall_event"
    assert det.update(2, 1.2, (50, 190, 210, 260), horiz_kp)["event_status"] == "continuing_fall"

    ended = det.close_missing_tracks(seen_track_ids=[1], timestamp=1.5)
    assert len(ended) == 1
    assert ended[0]["track_id"] == 2
    assert ended[0]["event_status"] == "fall_event_ended"


def test_pose_fall_detector_grace_frames_bridges_flicker():
    det = PoseFallDetector(min_hold_seconds=0.6, window_seconds=2.0, grace_frames=2)
    standing_kp = _make_keypoints((100, 100), (100, 170))
    horiz_kp = _make_keypoints((140, 220), (80, 225))

    assert det.update(1, 0.0, (70, 50, 130, 250), standing_kp)["event_status"] == "none"
    assert det.update(1, 0.2, (50, 190, 210, 260), horiz_kp)["event_status"] == "none"
    # Two noisy upright/flicker frames within grace_frames=2 must not reset fall_start.
    assert det.update(1, 0.4, (70, 50, 130, 250), standing_kp)["event_status"] == "none"
    assert det.update(1, 0.5, (70, 50, 130, 250), standing_kp)["event_status"] == "none"
    # Back to horizontal at t=0.8 (>= 0.6 s after t=0.2) -> fires immediately.
    triggered = det.update(1, 0.8, (50, 190, 210, 260), horiz_kp)
    assert triggered["event_status"] == "new_fall_event"
    assert "fall_score" in triggered
    assert "fall_probability" not in triggered


def test_pose_fall_detector_ignores_wide_bbox_when_torso_upright():
    det = PoseFallDetector(angle_threshold_deg=55.0, aspect_threshold=1.1, min_hold_seconds=0.6)
    upright_kp = _make_keypoints((100, 120), (100, 190))
    crouching_upright_kp = _make_keypoints((100, 200), (100, 260))

    assert det.update(1, 0.0, (70, 50, 130, 250), upright_kp)["event_status"] == "none"
    # Wide bbox (width=200 > height=110 => aspect=1.82 >= 1.1) after hip drop,
    # but visible torso keypoints are strictly upright (0 deg) -> must NOT alert.
    for t in (0.2, 0.6, 1.0, 1.4):
        res = det.update(1, t, (0, 170, 200, 280), crouching_upright_kp)
        assert res["event_status"] == "none"
        assert res["has_torso_keypoints"] is True


def test_incidents_accepts_fall_score_column(tmp_path):
    fall_log = tmp_path / "fall_detection_log.csv"
    fall_log.write_text(
        "timestamp,track_id,zone,fall_score,event_status\n"
        "1.0,5,general,0.88,new_fall_event\n"
        "2.0,5,general,0.10,fall_event_ended\n"
    )
    out = tmp_path / "incidents.csv"
    records = build_fall_incidents(fall_log, out)
    assert len(records) == 1
    assert records[0]["confidence"] == 0.88
    assert records[0]["track_id"] == "5"


@pytest.mark.parametrize("incident_id,decision", [(1, "approved"), (2, "rejected")])
def test_review_records_decision(tmp_path, incident_id, decision):
    reviews_csv = tmp_path / "reviews.csv"
    assert review(incident_id, decision, reviews_csv=reviews_csv) == decision


def test_review_rejects_unknown_decision(tmp_path):
    with pytest.raises(ValueError):
        review(3, "maybe", reviews_csv=tmp_path / "reviews.csv")


def test_reviews_survive_incident_rebuild_and_repeat_hazard_logic(tmp_path):
    reviews_csv = tmp_path / "reviews.csv"
    df_v1 = pd.DataFrame(
        [
            {"incident_id": 1, "type": "no_gloves", "start_time": 0.0, "end_time": 2.0, "track_id": "1", "status": "pending"},
            {"incident_id": 2, "type": "no_gloves", "start_time": 5.0, "end_time": 7.0, "track_id": "1", "status": "pending"},
            {"incident_id": 3, "type": "no_gloves", "start_time": 10.0, "end_time": 12.0, "track_id": "2", "status": "pending"},
            {"incident_id": 4, "type": "fall_candidate", "start_time": 1.0, "end_time": 2.0, "track_id": "unknown", "status": "pending"},
            {"incident_id": 5, "type": "fall_candidate", "start_time": 3.0, "end_time": 4.0, "track_id": "unknown", "status": "pending"},
            {"incident_id": 6, "type": "fall_candidate", "start_time": 6.0, "end_time": 7.0, "track_id": "unknown", "status": "pending"},
        ]
    )
    for _, row in df_v1.head(3).iterrows():
        review(row["incident_id"], "approved", key=incident_key(row), reviews_csv=reviews_csv)

    # Rebuild incidents with shifted IDs (new row inserted at top) and reset status="pending".
    df_v2 = df_v1.copy()
    df_v2["incident_id"] = df_v2["incident_id"] + 10
    df_v2["status"] = "pending"

    merged = apply_reviews(df_v2, reviews_csv=reviews_csv)
    assert list(merged["status"]) == [
        "approved", "approved", "approved",
        "pending", "pending", "pending",
    ]

    confirmed, pending = compute_repeat_hazards(merged, min_count=3)
    assert dict(confirmed) == {"no_gloves": 3}
    assert dict(pending) == {"fall_candidate": 3}


def test_split_dataset_group_sep_prevents_leakage(tmp_path):
    src = tmp_path / "src"
    (src / "images" / "train").mkdir(parents=True)
    (src / "labels" / "train").mkdir(parents=True)
    (src / "data.yaml").write_text("names: [helmet]\n")

    for site in ("siteA", "siteB", "siteC"):
        for idx in range(2):
            stem = f"{site}_frame_{idx}"
            (src / "images" / "train" / f"{stem}.jpg").write_bytes(b"img")
            (src / "labels" / "train" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n")

    dest = tmp_path / "dest"
    split_dataset(src, dest, train_count=2, val_count=2, test_count=2, seed=42, group_sep="_frame_")

    split_sites = {}
    for split in ("train", "val", "test"):
        split_sites[split] = {
            p.stem.split("_frame_")[0] for p in (dest / "images" / split).glob("*.jpg")
        }
    assert split_sites["train"].isdisjoint(split_sites["val"])
    assert split_sites["train"].isdisjoint(split_sites["test"])
    assert split_sites["val"].isdisjoint(split_sites["test"])


def test_match_pose_to_ppe_tracks_one_to_one():
    pose_boxes = [
        (10, (10, 10, 110, 210)),   # strongly overlaps PPE id=2
        (11, (300, 10, 400, 210)),  # unmatched pose track
    ]
    ppe_persons = [
        {"track_id": 2, "box": (15, 12, 112, 208)},
        {"track_id": 5, "box": (500, 20, 600, 220)},
    ]
    mapping = match_pose_to_ppe_tracks(pose_boxes, ppe_persons, iou_threshold=0.3)
    assert mapping == {10: "2", 11: "pose:11"}


def test_zones_and_intrusions_normalized_coords():
    zones = [
        {
            "name": "restricted_bay",
            "normalized": True,
            "restricted": True,
            "polygon": [[0.5, 0.5], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0]],
        },
        {
            "name": "walkway",
            "normalized": True,
            "restricted": False,
            "polygon": [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]],
        },
    ]
    assert point_in_polygon((75, 75), [(50, 50), (100, 50), (100, 100), (50, 100)])
    assert not point_in_polygon((10, 10), [(50, 50), (100, 50), (100, 100), (50, 100)])

    persons = [
        {"track_id": 1, "box": (600, 400, 700, 700), "confidence": 0.9},  # ground=(650,700) in restricted_bay
        {"track_id": 2, "box": (100, 400, 200, 700), "confidence": 0.9},  # ground=(150,700) in walkway
        {"track_id": 3, "box": (100, 50, 200, 200), "confidence": 0.9},   # ground=(150,200) outside -> general
    ]
    assert primary_zone_name(persons[0]["box"], zones, 1000, 1000) == "restricted_bay"
    assert primary_zone_name(persons[1]["box"], zones, 1000, 1000) == "walkway"
    assert primary_zone_name(persons[2]["box"], zones, 1000, 1000) == "general"

    intrusions = check_zone_intrusions(persons, zones, 1000, 1000)
    assert len(intrusions) == 1
    assert intrusions[0]["track_id"] == 1
    assert intrusions[0]["zone"] == "restricted_bay"


def test_forklift_proximity_alerts():
    persons = [
        {"track_id": 1, "box": (200, 300, 260, 500)},  # close to forklift
        {"track_id": 2, "box": (900, 300, 960, 500)},  # far away
    ]
    forklifts = [
        {"track_id": 7, "box": (280, 250, 460, 500)},  # height=250, threshold=1.5*250=375
    ]
    alerts = check_forklift_proximity(persons, forklifts, proximity_ratio=1.5)
    assert len(alerts) == 1
    assert alerts[0]["track_id"] == 1
    assert alerts[0]["violation"] == "forklift_proximity"
    assert alerts[0]["distance_px"] == 140.0


def test_zone_propagates_through_incident_pipeline(tmp_path):
    fall_log = tmp_path / "fall_detection_log.csv"
    fall_log.write_text(
        "timestamp,track_id,zone,fall_probability,event_status\n"
        "1.0,2,forklift_lane,0.91,new_fall_event\n"
        "2.0,2,forklift_lane,0.10,fall_event_ended\n"
    )
    viol_log = tmp_path / "tracked_violation_log.csv"
    viol_log.write_text(
        "frame_number,timestamp,track_id,violation,confidence,zone\n"
        "1,0.0,2,forklift_proximity,0.85,forklift_lane\n"
        "2,0.2,2,forklift_proximity,0.88,forklift_lane\n"
        "3,0.4,2,forklift_proximity,0.90,forklift_lane\n"
        "4,0.6,2,forklift_proximity,0.87,forklift_lane\n"
        "5,0.8,2,forklift_proximity,0.86,forklift_lane\n"
    )
    ppe_report = tmp_path / "tracked_incident_report.csv"
    inc_csv = tmp_path / "incidents.csv"

    group_ppe_violations(viol_log, ppe_report, time_gap=1.0)
    build_fall_incidents(fall_log, inc_csv)
    append_ppe_incidents(inc_csv, ppe_report, min_detections=5)

    df = pd.read_csv(inc_csv)
    assert list(df["type"]) == ["fall_candidate", "forklift_proximity"]
    assert list(df["zone"]) == ["forklift_lane", "forklift_lane"]
    assert list(df["track_id"].astype(str)) == ["2", "2"]


def test_langgraph_triage_pause_resume_and_routing(tmp_path):
    db = tmp_path / "triage.sqlite"
    esc_csv = tmp_path / "escalations.csv"

    # 1. HIGH risk fall: pause in SQLite first, then resume in a separate call -> escalated.
    fall_row = {
        "incident_id": 1,
        "type": "fall_candidate",
        "track_id": "2",
        "zone": "forklift_lane",
        "confidence": 0.92,
        "start_time": 4.0,
        "end_time": 5.2,
    }
    paused = start_triage("k_fall", fall_row, prior_approved_of_type=0, db_path=db)
    assert paused["risk_level"] == "HIGH"
    assert "action" not in paused  # still paused at human_review interrupt

    done_fall = resume_triage("k_fall", "approved", db_path=db, escalations_csv=esc_csv)
    assert done_fall["action"] == "escalated"
    assert len(load_escalations(esc_csv)) == 1

    # 2. LOW risk non-repeat approved -> logged (not escalated).
    glove_row = {
        "incident_id": 2,
        "type": "no_gloves",
        "track_id": "1",
        "zone": "unknown",
        "confidence": 0.85,
        "start_time": 0.0,
        "end_time": 3.0,
    }
    logged = review_with_triage(
        "k_glove_1", glove_row, "approved", prior_approved_of_type=0, db_path=db, escalations_csv=esc_csv
    )
    assert logged["risk_level"] == "LOW"
    assert logged["action"] == "logged"
    assert len(load_escalations(esc_csv)) == 1

    # 3. LOW risk reaching 3rd approved (prior=2) -> escalated as repeat hazard.
    rep = review_with_triage(
        "k_glove_3", {**glove_row, "incident_id": 3}, "approved",
        prior_approved_of_type=2, db_path=db, escalations_csv=esc_csv,
    )
    assert rep["is_repeat_hazard"] is True
    assert rep["action"] == "escalated"
    assert len(load_escalations(esc_csv)) == 2

    # 4. Rejected HIGH risk -> false_alarm (never escalated).
    rej = review_with_triage(
        "k_fall_rej", {**fall_row, "incident_id": 4}, "rejected",
        prior_approved_of_type=0, db_path=db, escalations_csv=esc_csv,
    )
    assert rej["action"] == "false_alarm"
    assert len(load_escalations(esc_csv)) == 2
