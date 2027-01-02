"""Persistent human review storage with atomic writes and hazard summaries.

Replaces the ephemeral InMemorySaver LangGraph wrapper (which reset on restart
and re-invoked from START on each click) with a simple, durable CSV store keyed
by incident signature so rebuilding incidents.csv never wipes past reviews.
"""
import csv
import os
from pathlib import Path
import tempfile
from typing import Dict, Mapping, Tuple

import pandas as pd

from config import DEFAULT_REPEAT_HAZARD_COUNT, REVIEWS_CSV

VALID_DECISIONS = ("approved", "rejected")
REVIEW_FIELDS = ["incident_key", "incident_id", "status"]


def incident_key(row: Mapping) -> str:
    """Stable key identifying an incident even if numeric IDs shift."""
    return (
        f"{row['type']}|{float(row['start_time']):.2f}|"
        f"{float(row['end_time']):.2f}|{row.get('track_id', 'unknown')}"
    )


def _atomic_write_csv(path: Path, fieldnames, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_reviews(reviews_csv: Path = REVIEWS_CSV) -> Dict[str, Dict]:
    """Load saved review decisions keyed by ``incident_key``."""
    if not reviews_csv.exists():
        return {}
    reviews: Dict[str, Dict] = {}
    with open(reviews_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") in VALID_DECISIONS:
                reviews[row["incident_key"]] = row
    return reviews


def save_review(
    key: str,
    incident_id: int,
    decision: str,
    reviews_csv: Path = REVIEWS_CSV,
) -> str:
    """Validate and atomically persist a human review decision."""
    if decision not in VALID_DECISIONS:
        raise ValueError(f"decision must be one of {VALID_DECISIONS}, got {decision!r}")
    reviews = load_reviews(reviews_csv)
    reviews[key] = {
        "incident_key": key,
        "incident_id": str(incident_id),
        "status": decision,
    }
    _atomic_write_csv(reviews_csv, REVIEW_FIELDS, reviews.values())
    return decision


def review(
    incident_id: int,
    decision: str,
    key: str = "",
    reviews_csv: Path = REVIEWS_CSV,
) -> str:
    """Record an approve/reject decision (backwards-compatible entry point)."""
    effective_key = key or f"id|{int(incident_id)}"
    return save_review(effective_key, int(incident_id), decision, reviews_csv=reviews_csv)


def apply_reviews(incidents_df: pd.DataFrame, reviews_csv: Path = REVIEWS_CSV) -> pd.DataFrame:
    """Overlay persisted decisions onto an incidents DataFrame without mutating input."""
    df = incidents_df.copy()
    reviews = load_reviews(reviews_csv)
    if df.empty or not reviews:
        return df

    statuses = []
    for _, row in df.iterrows():
        k = incident_key(row)
        fallback_k = f"id|{int(row['incident_id'])}"
        if k in reviews:
            statuses.append(reviews[k]["status"])
        elif fallback_k in reviews:
            statuses.append(reviews[fallback_k]["status"])
        else:
            statuses.append(row.get("status", "pending"))
    df["status"] = statuses
    return df


def compute_repeat_hazards(
    df: pd.DataFrame,
    min_count: int = DEFAULT_REPEAT_HAZARD_COUNT,
) -> Tuple[pd.Series, pd.Series]:
    """Return ``(confirmed_counts, pending_counts)`` per incident type.

    Only ``approved`` incidents count as confirmed repeat hazards so unreviewed
    false alarms do not trigger hazard warnings.
    """
    if df.empty:
        empty = pd.Series(dtype="int64")
        return empty, empty

    confirmed = df[df["status"] == "approved"]["type"].value_counts()
    confirmed = confirmed[confirmed >= min_count]
    pending = df[df["status"] == "pending"]["type"].value_counts()
    return confirmed, pending
