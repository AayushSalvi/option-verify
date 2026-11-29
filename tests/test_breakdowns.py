"""Per-event-type breakdowns (E1, E3) and the E3 failure-case file."""

import shutil

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import FIXTURES, REPO_ROOT
from optionverify.analysis.breakdowns import e1_by_event_type, e3_by_event_type, with_event_type
from optionverify.analysis.e3_report import failure_cases
from optionverify.cli import app
from test_e3 import data_dir, run_dir, verified  # noqa: F401  (fixtures)

DATA = REPO_ROOT / "data"


def e1_rows() -> pd.DataFrame:
    # E001 is a special dividend, E002 a non-standard split, E003 a standard split.
    rows = []
    for event, wrong in (("E001", 1), ("E002", 0), ("E003", 2)):
        for i in range(4):
            rows.append({"event_id": event, "question_id": f"{event}-Q{i}", "model": "qwen3-8b",
                         "think": False, "seed": 0, "condition": "correct", "answerable": True,
                         "correctness": "hallucinated" if i < wrong else "correct",
                         "support": "supported"})  # fmt: skip
    return pd.DataFrame(rows)


def test_event_types_come_from_events_csv():
    df = with_event_type(e1_rows(), DATA)
    assert dict(zip(df.event_id, df.event_type, strict=True)) == {
        "E001": "dividend_special",
        "E002": "split_nonstandard",
        "E003": "split_standard",
    }
    with pytest.raises(ValueError, match="not in events.csv"):
        with_event_type(e1_rows().assign(event_id="E999"), DATA)


def test_e1_breakdown_has_sizes_and_rates():
    t = e1_by_event_type(e1_rows(), DATA, B=200)
    h = t[t.metric == "hallucination_rate"].set_index("event_type")
    assert h.loc["dividend_special", "point"] == pytest.approx(0.25)
    assert h.loc["split_nonstandard", "point"] == 0.0
    assert h.loc["split_standard", "point"] == pytest.approx(0.5)
    assert (h["n_events"] == 1).all() and (h["n_rows"] == 4).all()
    assert set(t.metric) == {"coverage", "hallucination_rate", "accuracy_answerable",
                             "selective_risk"}  # fmt: skip


def test_e3_breakdown_by_verifier_and_type(verified, data_dir):  # noqa: F811
    shutil.copy(FIXTURES / "events.csv", data_dir / "events.csv")
    t = e3_by_event_type(verified, data_dir, B=200)
    assert set(t.verifier) == {"v0", "v1", "v2"}
    assert set(t.event_type) == {"split_standard", "split_nonstandard"}
    removed = t[(t.metric == "errors_removed_rate") & (t.verifier == "v2")]
    assert (removed["point"] == 1.0).all()  # V2 removes every hallucination in the fixture


def test_e3_failure_cases(verified, data_dir, tmp_path):  # noqa: F811
    md = failure_cases(verified, data_dir / "questions" / "questions.jsonl",
                       tmp_path / "e3.md").read_text()  # fmt: skip
    wrong_kept, v2_withheld, v1_withheld = md.split("\n## ")[1:4]
    assert "None in this run." in wrong_kept and "None in this run." in v2_withheld
    # The right answer with an invented quote: V1 withholds it, V2 keeps it.
    assert "E902-Q2" in v1_withheld and "Strike prices stay put by decree." in v1_withheld
    assert "**Model answer:** `false`" in v1_withheld  # the asserted answer, not UNKNOWN


def test_cli_writes_breakdowns_and_cases(verified, run_dir, data_dir, tmp_path):  # noqa: F811
    shutil.copy(FIXTURES / "events.csv", data_dir / "events.csv")
    out = tmp_path / "results"
    res = CliRunner().invoke(app, [
        "e3-report", "--run", str(run_dir), "--no-curve", "--data-dir", str(data_dir),
        "--out-dir", str(out / "tables"), "--failures-dir", str(out / "failures"),
    ])  # fmt: skip
    assert res.exit_code == 0, res.output
    assert (out / "tables" / "e3_by_event_type.csv").exists()
    assert (out / "failures" / "e3.md").exists()
