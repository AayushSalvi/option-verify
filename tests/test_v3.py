"""E3 V3 (optional): MiniCheck scoring of cached answers, dev calibration, test report.
A stand-in scorer replaces the model, so no torch or download is needed."""

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO_ROOT
from optionverify.analysis import v3_report
from optionverify.cli import app
from optionverify.inference import run as run_mod
from optionverify.scoring.score import score_run as score_answers
from optionverify.v3.minicheck import make_claim, score_run, self_check
from optionverify.verify.run import KEY, verify_run
from test_inference import FakeServer, make_client

DATA = REPO_ROOT / "data"


class StandIn:
    """Support = the claim's value appears in the document. Records every pair it scores."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(self, pairs):
        self.calls += list(pairs)
        return [0.9 if claim.rsplit(" ", 1)[-1].rstrip(".") in doc else 0.1 for doc, claim in pairs]


def test_claim_is_question_plus_answer_as_a_sentence():
    q = "How many shares will each adjusted XYZ option deliver?"
    assert make_claim(q, 200) == f"{q} The answer is 200."
    assert make_claim(q, 12.5) == f"{q} The answer is 12.5."
    assert make_claim("Was the strike adjusted?", False).endswith("The answer is no.")
    assert make_claim("New symbol", "XYZ1") == "New symbol: XYZ1."


def test_self_check_catches_a_flipped_model():
    assert self_check(StandIn())[0] == 0.9
    with pytest.raises(RuntimeError, match="self-check failed"):
        self_check(lambda pairs: [0.1, 0.9])


@pytest.fixture(scope="module")
def e1_run(tmp_path_factory):
    """A small E1 dev run from the fake server, scored and verified like the real pipeline."""
    tmp = tmp_path_factory.mktemp("v3")
    cfg = (REPO_ROOT / "configs" / "e1.yaml").read_text().replace(
        "models: [qwen3-8b, qwen3-32b]", "models: [qwen3-8b]")  # fmt: skip
    (tmp / "e1.yaml").write_text(cfg)
    s = run_mod.run_experiment(
        tmp / "e1.yaml", "dev", models_path=REPO_ROOT / "configs" / "models.yaml",
        data_dir=DATA, runs_dir=tmp / "runs", root=REPO_ROOT, limit=6,
        clients={"qwen3-8b": make_client(tmp, FakeServer())},
    )  # fmt: skip
    run_dir = Path(s["path"])
    score_answers(run_dir, DATA)
    verify_run(run_dir, verifiers=["v0", "v1", "v2"], conditions=["correct", "correct+4"],
               data_dir=DATA)  # fmt: skip
    return run_dir


def test_scores_cover_memo_conditions_and_dedupe_repeats(e1_run):
    scorer = StandIn()
    scores = pd.read_parquet(score_run(e1_run, scorer, data_dir=DATA))
    assert set(scores["condition"]) == {"correct", "correct+4"}
    assert len(scores) == 6 * 2 * 2 * 3  # questions x conditions x thinking x seeds
    assert set(scores["reason"]) <= {"scored", "nothing asserted", "cited source not in context"}
    assert len(scorer.calls) == len(set(scorer.calls))  # each (memo, claim) scored once
    assert scores.loc[scores["reason"] == "nothing asserted", "score"].isna().all()
    assert (scores.loc[scores["reason"] == "cited source not in context", "score"] == 0).all()
    assert not scores.duplicated(KEY).any()


# --------------------------------------------------------------------------- calibration


def dev_frames(tmp_path: Path, rows: list[tuple[str, float | None]], split: str = "dev") -> Path:
    """A run folder with scored.parquet, v3_scores.parquet and meta.json from (label, score)."""
    d = tmp_path / f"e1-{split}-x"
    d.mkdir()
    keys = [{"run_id": d.name, "question_id": f"E{i:03d}-Q1", "condition": "correct",
             "model": "qwen3-8b", "think": False, "seed": 0} for i in range(len(rows))]  # fmt: skip
    pd.DataFrame([{**k, "event_id": k["question_id"][:4], "correctness": label,
                   "answerable": True, "answer": "1", "support": "supported"}
                  for k, (label, _) in zip(keys, rows, strict=True)]).to_parquet(
        d / "scored.parquet")  # fmt: skip
    pd.DataFrame([{**k, "score": s, "reason": "scored"}
                  for k, (_, s) in zip(keys, rows, strict=True)]).to_parquet(
        d / "v3_scores.parquet")  # fmt: skip
    (d / "meta.json").write_text(json.dumps({"split": split}))
    return d


def test_calibration_maximizes_removed_minus_false_rejection(tmp_path):
    rows = [
        ("hallucinated", 0.2),
        ("hallucinated", 0.3),
        ("hallucinated", 0.8),
        ("correct", 0.35),
        ("correct", 0.9),
        ("correct", 0.95),
        ("over_abstain", None),
    ]
    result = v3_report.calibrate(dev_frames(tmp_path, rows))
    # 0.35 withholds 0.2 and 0.3: 2/3 errors removed, no correct answer lost (J = 0.667).
    # 0.30 removes only 1/3; 0.40-0.80 also withhold the correct 0.35 (J = 0.333).
    assert result["threshold"] == 0.35
    best = next(g for g in result["grid"] if g["threshold"] == 0.35)
    assert best["errors_removed"] == pytest.approx(2 / 3) and best["false_rejection"] == 0
    assert result["n_hallucinated"] == 3 and result["n_correct"] == 3


def test_ties_go_to_the_threshold_nearest_one_half(tmp_path):
    rows = [("hallucinated", 0.01), ("correct", 0.99)]
    assert v3_report.calibrate(dev_frames(tmp_path, rows))["threshold"] == 0.5


def test_calibration_refuses_a_test_run(tmp_path):
    with pytest.raises(ValueError, match="calibrate on dev only"):
        v3_report.calibrate(dev_frames(tmp_path, [("correct", 0.9)], split="test"))


def test_threshold_file_must_come_from_dev(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"threshold": 0.4, "dev_run": "e1-test-abc"}))
    with pytest.raises(ValueError, match="not calibrated on a dev run"):
        v3_report.read_threshold(p)
    p.write_text(json.dumps({"threshold": 0.4, "dev_run": "e1-dev-abc"}))
    assert v3_report.read_threshold(p) == 0.4


def test_verdicts_never_withhold_unscored_rows():
    s = pd.DataFrame([{k: "x" for k in KEY} | {"score": v} for v in (None, 0.2, 0.6)])
    assert v3_report.verdicts(s, 0.5)["keep"].tolist() == [True, False, True]


# --------------------------------------------------------------------------- report


def test_report_adds_v3_to_the_e3_tables_and_draws_the_curve(e1_run, tmp_path):
    score_run(e1_run, StandIn(), data_dir=DATA)
    t = tmp_path / "v3.json"
    t.write_text(json.dumps({"threshold": 0.5, "dev_run": "e1-dev-x"}))
    res = CliRunner().invoke(app, ["v3-report", "--run", str(e1_run), "--threshold-file", str(t),
                                   "--tables-dir", str(tmp_path / "tables"),
                                   "--figures-dir", str(tmp_path / "figs")])  # fmt: skip
    assert res.exit_code == 0, res.output
    op = pd.read_csv(tmp_path / "tables" / "e3_v3_operating.csv")
    assert set(op["verifier"]) == {"v0", "v1", "v2", "v3"}
    curve = pd.read_csv(tmp_path / "tables" / "e3_v3_curve.csv")
    v3 = curve[curve["system"] == "v3"]
    assert len(v3) == len(v3_report.THRESHOLDS) and v3["operating"].sum() == 1
    assert (tmp_path / "figs" / "e3_v3_risk_coverage.png").exists()
