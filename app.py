from pathlib import Path

import pandas as pd
import streamlit as st

from review import review

FOLDER = Path(__file__).parent / "outputs" / "integration"
CSV = FOLDER / "incidents.csv"
VIDEO = FOLDER / "integrated_h264.mp4"

st.title("Factory Safety Monitor")
df = pd.read_csv(CSV)

pick = st.selectbox(
    "Incident", df["incident_id"],
    format_func=lambda i: f"{i}: {df.loc[df.incident_id == i, 'type'].iloc[0]} at {df.loc[df.incident_id == i, 'start_time'].iloc[0]} s",
)
row = df.index[df.incident_id == pick][0]

# start 2 seconds early, because each prediction looks back over 16 frames
st.video(str(VIDEO), start_time=max(int(df.at[row, "start_time"]) - 2, 0))

left, right = st.columns(2)
if left.button("Approve (real)"):
    df.at[row, "status"] = review(pick, "approved")
    df.to_csv(CSV, index=False)
if right.button("Reject (false alarm)"):
    df.at[row, "status"] = review(pick, "rejected")
    df.to_csv(CSV, index=False)

st.subheader("Incidents")
st.dataframe(df, hide_index=True)

st.subheader("Review status")
st.bar_chart(df["status"].value_counts())

st.subheader("Repeat hazards")
counts = df[df["status"] != "rejected"]["type"].value_counts()
if counts.empty:
    st.write("No incidents to count.")
else:
    st.bar_chart(counts)
    for name, n in counts[counts >= 3].items():
        st.warning(f"Repeat hazard: {name} ({n} incidents, including unreviewed)")
