import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from review import review

ROOT = Path(__file__).parent


def run(folder, script):
    subprocess.run([sys.executable, str(folder / script)], check=True)


def test_incident_grouping_and_flicker_filter(tmp_path):
    shutil.copy(ROOT / "incidents.py", tmp_path)
    shutil.copy(ROOT / "add_ppe.py", tmp_path)
    out = tmp_path / "outputs" / "integration"
    out.mkdir(parents=True)
    (out / "fall_detection_log.csv").write_text(
        "timestamp,fall_probability,event_status\n"
        "1,0.95,new_fall_event\n2,0.99,continuing_fall\n"
        "3,0.2,fall_event_ended\n4,0.93,new_fall_event\n")
    (tmp_path / "tracked_incident_report.csv").write_text(
        "incident_id,track_id,violation,start_time,end_time,detection_count,max_confidence\n"
        "1,1,no_gloves,0,4,5,0.8\n2,2,no_helmet,5,5,4,0.6\n")

    run(tmp_path, "incidents.py")
    run(tmp_path, "add_ppe.py")

    df = pd.read_csv(out / "incidents.csv")
    assert list(df["type"]) == ["fall_candidate", "fall_candidate", "no_gloves"]
    assert df.loc[0, "confidence"] == 0.99
    assert df.loc[0, "end_time"] == 2


@pytest.mark.parametrize("decision", ["approved", "rejected"])
def test_review_records_decision(decision):
    assert review(1, decision) == decision


def test_review_rejects_unknown_decision():
    with pytest.raises(ValueError):
        review(2, "maybe")
