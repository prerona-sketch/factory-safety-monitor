"""Streamlit dashboard for reviewing detected safety incidents.

Human decisions are stored separately in ``outputs/integration/reviews.csv`` so
re-running detection and incident grouping never wipes past reviews.
"""
import pandas as pd
import streamlit as st

from config import (
    ESCALATIONS_CSV,
    H264_VIDEO_NAME,
    INCIDENTS_CSV,
    OUTPUT_DIR,
    REVIEWS_CSV,
    TRIAGE_DB_PATH,
)
from review import (
    apply_reviews,
    compute_repeat_hazards,
    incident_key,
    review,
)
from triage_graph import load_escalations, review_with_triage

VIDEO = OUTPUT_DIR / H264_VIDEO_NAME

st.title("Factory Safety Monitor")

if not INCIDENTS_CSV.exists():
    st.error(f"Missing incidents file: {INCIDENTS_CSV}")
    st.stop()

raw_df = pd.read_csv(INCIDENTS_CSV)
df = apply_reviews(raw_df, reviews_csv=REVIEWS_CSV)

if df.empty:
    st.info("No incidents recorded.")
    st.stop()

pick = st.selectbox(
    "Incident",
    df["incident_id"],
    format_func=lambda i: (
        f"{i}: {df.loc[df.incident_id == i, 'type'].iloc[0]} "
        f"at {df.loc[df.incident_id == i, 'start_time'].iloc[0]} s "
        f"({df.loc[df.incident_id == i, 'status'].iloc[0]})"
    ),
)
row_idx = df.index[df.incident_id == pick][0]
selected = df.loc[row_idx]
selected_key = incident_key(selected)

# Start 2 seconds early to show context leading up to the alert.
if VIDEO.exists():
    st.video(str(VIDEO), start_time=max(int(selected["start_time"]) - 2, 0))
else:
    st.warning(
        f"Video not found at `{VIDEO}`. Run `python integrated_detection.py` "
        "to generate the H.264 replay video."
    )

prior_approved = int(
    ((df["type"] == selected["type"]) & (df["status"] == "approved") & (df.index != row_idx)).sum()
)

left, right = st.columns(2)
if left.button("Approve (real)"):
    review(pick, "approved", key=selected_key, reviews_csv=REVIEWS_CSV)
    result = review_with_triage(
        selected_key,
        selected,
        "approved",
        prior_approved_of_type=prior_approved,
        db_path=TRIAGE_DB_PATH,
        escalations_csv=ESCALATIONS_CSV,
    )
    st.session_state["last_triage_summary"] = result.get("summary", "")
    st.rerun()
if right.button("Reject (false alarm)"):
    review(pick, "rejected", key=selected_key, reviews_csv=REVIEWS_CSV)
    result = review_with_triage(
        selected_key,
        selected,
        "rejected",
        prior_approved_of_type=prior_approved,
        db_path=TRIAGE_DB_PATH,
        escalations_csv=ESCALATIONS_CSV,
    )
    st.session_state["last_triage_summary"] = result.get("summary", "")
    st.rerun()

if st.session_state.get("last_triage_summary"):
    st.info(st.session_state["last_triage_summary"])

st.subheader("Incidents")
st.dataframe(df, hide_index=True)

st.subheader("Review status")
st.bar_chart(df["status"].value_counts())

st.subheader("Escalations (LangGraph triage workflow)")
escalations = load_escalations(ESCALATIONS_CSV)
if not escalations:
    st.write("No escalated incidents yet.")
else:
    st.dataframe(pd.DataFrame(escalations), hide_index=True)

st.subheader("Repeat hazards")
confirmed, pending = compute_repeat_hazards(df)
if confirmed.empty:
    st.write("No confirmed repeat hazards (3+ approved incidents of the same type).")
else:
    st.bar_chart(confirmed)
    for name, n in confirmed.items():
        st.warning(f"Confirmed repeat hazard: {name} ({n} approved incidents)")

if not pending.empty:
    st.caption(
        "Unreviewed (pending) alerts excluded from repeat-hazard warnings: "
        + ", ".join(f"{name}: {n}" for name, n in pending.items())
    )
