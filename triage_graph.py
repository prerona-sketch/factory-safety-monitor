"""Multi-step LangGraph incident triage & escalation workflow with SQLite persistence.

Graph flow:
    START -> assess_risk -> check_repeat_hazard -> human_review (interrupt)
        ├─ rejected                              -> log_false_alarm -> END
        ├─ approved + (HIGH risk or repeat >= 3) -> escalate        -> END
        └─ approved (otherwise)                  -> log_confirmed   -> END

Uses ``SqliteSaver`` so paused review threads genuinely survive restarts (no
LLM API key required).
"""
from contextlib import contextmanager
import csv
from pathlib import Path
import sqlite3
from typing import Dict, Mapping, Optional, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from config import (
    DEFAULT_REPEAT_HAZARD_COUNT,
    ESCALATIONS_CSV,
    OUTPUT_DIR,
    TRIAGE_DB_PATH,
)

HIGH_RISK_TYPES = {"fall_candidate", "forklift_proximity"}
MEDIUM_RISK_TYPES = {"zone_intrusion", "no_helmet", "no_vest"}
VALID_DECISIONS = ("approved", "rejected")
ESCALATION_FIELDS = [
    "incident_key",
    "incident_id",
    "type",
    "track_id",
    "zone",
    "risk_level",
    "is_repeat_hazard",
    "action",
    "summary",
]


class TriageState(TypedDict, total=False):
    incident_key: str
    incident_id: int
    incident_type: str
    track_id: str
    zone: str
    confidence: float
    start_time: float
    end_time: float
    prior_approved_of_type: int
    risk_level: str
    is_repeat_hazard: bool
    decision: str
    action: str
    summary: str


def _assess_risk(state: TriageState) -> Dict:
    itype = state["incident_type"].lower()
    if itype in HIGH_RISK_TYPES:
        risk = "HIGH"
    elif itype in MEDIUM_RISK_TYPES:
        risk = "MEDIUM"
    else:
        risk = "LOW"
    return {"risk_level": risk}


def _check_repeat_hazard(state: TriageState) -> Dict:
    prior = int(state.get("prior_approved_of_type", 0))
    # Repeat hazard once total approved occurrences reach DEFAULT_REPEAT_HAZARD_COUNT.
    return {"is_repeat_hazard": (prior + 1) >= DEFAULT_REPEAT_HAZARD_COUNT}


def _human_review(state: TriageState) -> Dict:
    decision = interrupt(
        {
            "incident_id": state["incident_id"],
            "type": state["incident_type"],
            "risk_level": state["risk_level"],
            "is_repeat_hazard": state["is_repeat_hazard"],
        }
    )
    if decision not in VALID_DECISIONS:
        raise ValueError(f"decision must be one of {VALID_DECISIONS}, got {decision!r}")
    return {"decision": decision}


def _route_after_review(state: TriageState) -> str:
    if state["decision"] == "rejected":
        return "log_false_alarm"
    if state["risk_level"] == "HIGH" or state["is_repeat_hazard"]:
        return "escalate"
    return "log_confirmed"


def _log_false_alarm(state: TriageState) -> Dict:
    summary = (
        f"Rejected false alarm: {state['incident_type']} "
        f"(track {state['track_id']}, {state['start_time']:.2f}s, conf {state['confidence']:.2f})."
    )
    return {"action": "false_alarm", "summary": summary}


def _escalate(state: TriageState) -> Dict:
    reason = "HIGH risk" if state["risk_level"] == "HIGH" else "repeat hazard (3+ approved)"
    summary = (
        f"ESCALATED [{reason}]: {state['incident_type']} at {state['start_time']:.2f}s "
        f"(worker {state['track_id']}, zone {state['zone']}, conf {state['confidence']:.2f})."
    )
    return {"action": "escalated", "summary": summary}


def _log_confirmed(state: TriageState) -> Dict:
    summary = (
        f"Confirmed [{state['risk_level']}]: {state['incident_type']} at {state['start_time']:.2f}s "
        f"(worker {state['track_id']}, zone {state['zone']})."
    )
    return {"action": "logged", "summary": summary}


def _build_workflow() -> StateGraph:
    builder = StateGraph(TriageState)
    builder.add_node("assess_risk", _assess_risk)
    builder.add_node("check_repeat_hazard", _check_repeat_hazard)
    builder.add_node("human_review", _human_review)
    builder.add_node("log_false_alarm", _log_false_alarm)
    builder.add_node("escalate", _escalate)
    builder.add_node("log_confirmed", _log_confirmed)

    builder.add_edge(START, "assess_risk")
    builder.add_edge("assess_risk", "check_repeat_hazard")
    builder.add_edge("check_repeat_hazard", "human_review")
    builder.add_conditional_edges(
        "human_review",
        _route_after_review,
        {
            "log_false_alarm": "log_false_alarm",
            "escalate": "escalate",
            "log_confirmed": "log_confirmed",
        },
    )
    builder.add_edge("log_false_alarm", END)
    builder.add_edge("escalate", END)
    builder.add_edge("log_confirmed", END)
    return builder


@contextmanager
def _open_graph(db_path: Path = TRIAGE_DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()
        yield _build_workflow().compile(checkpointer=checkpointer)
    finally:
        conn.close()


def _append_escalation(state: TriageState, escalations_csv: Path = ESCALATIONS_CSV) -> None:
    escalations_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if escalations_csv.exists():
        with open(escalations_csv, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("incident_key") != state["incident_key"]]
    rows.append(
        {
            "incident_key": state["incident_key"],
            "incident_id": state["incident_id"],
            "type": state["incident_type"],
            "track_id": state["track_id"],
            "zone": state["zone"],
            "risk_level": state["risk_level"],
            "is_repeat_hazard": state["is_repeat_hazard"],
            "action": state["action"],
            "summary": state["summary"],
        }
    )
    with open(escalations_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ESCALATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def start_triage(
    key: str,
    row: Mapping,
    prior_approved_of_type: int = 0,
    db_path: Path = TRIAGE_DB_PATH,
) -> Dict:
    """Start (or read) a triage thread and pause it at ``human_review``."""
    config = {"configurable": {"thread_id": key}}
    with _open_graph(db_path) as graph:
        snapshot = graph.get_state(config)
        if snapshot.values:
            return dict(snapshot.values)
        initial: TriageState = {
            "incident_key": key,
            "incident_id": int(row["incident_id"]),
            "incident_type": str(row["type"]),
            "track_id": str(row.get("track_id", "unknown")),
            "zone": str(row.get("zone", "unknown")),
            "confidence": float(row.get("confidence", 0.0)),
            "start_time": float(row.get("start_time", 0.0)),
            "end_time": float(row.get("end_time", 0.0)),
            "prior_approved_of_type": int(prior_approved_of_type),
        }
        return dict(graph.invoke(initial, config))


def resume_triage(
    key: str,
    decision: str,
    db_path: Path = TRIAGE_DB_PATH,
    escalations_csv: Path = ESCALATIONS_CSV,
) -> Dict:
    """Resume a paused triage thread with the reviewer's approve/reject decision."""
    config = {"configurable": {"thread_id": key}}
    with _open_graph(db_path) as graph:
        result = dict(graph.invoke(Command(resume=decision), config))
    if result.get("action") == "escalated":
        _append_escalation(result, escalations_csv=escalations_csv)
    return result


def review_with_triage(
    key: str,
    row: Mapping,
    decision: str,
    prior_approved_of_type: int = 0,
    db_path: Path = TRIAGE_DB_PATH,
    escalations_csv: Path = ESCALATIONS_CSV,
) -> Dict:
    """Queue an incident if needed and resume it immediately with ``decision``."""
    config = {"configurable": {"thread_id": key}}
    with _open_graph(db_path) as graph:
        snapshot = graph.get_state(config)
        if not snapshot.next:
            initial: TriageState = {
                "incident_key": key,
                "incident_id": int(row["incident_id"]),
                "incident_type": str(row["type"]),
                "track_id": str(row.get("track_id", "unknown")),
                "zone": str(row.get("zone", "unknown")),
                "confidence": float(row.get("confidence", 0.0)),
                "start_time": float(row.get("start_time", 0.0)),
                "end_time": float(row.get("end_time", 0.0)),
                "prior_approved_of_type": int(prior_approved_of_type),
            }
            graph.invoke(initial, config)
        result = dict(graph.invoke(Command(resume=decision), config))

    if result.get("action") == "escalated":
        _append_escalation(result, escalations_csv=escalations_csv)
    return result


def load_escalations(escalations_csv: Path = ESCALATIONS_CSV) -> list:
    if not escalations_csv.exists():
        return []
    with open(escalations_csv, newline="") as f:
        return list(csv.DictReader(f))
