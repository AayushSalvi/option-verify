"""E3: verifiers over cached E1 answers, verdicts applied at scoring, and the E3 tables."""

import json
import shutil

import pandas as pd
import pytest

from conftest import FIXTURES, read_jsonl
from optionverify.analysis.e3_report import build_tables, load_verified
from optionverify.scoring.score import score_run
from optionverify.verify.run import verify_run

QUOTES = {
    "Q1": "Strike prices will be divided by 2.",
    "Q3": "New Deliverable Per Contract: 150 ABCD Industries Corp. Common Shares",
    "Q3_wrong": "Multiplier: 100 (e.g., a premium of 1.50 yields $150)",
    "Q4": "Strike Prices: No change",
}


def answer(value, source_id=None, quote=None):
    return json.dumps({"answer": value, "source_id": source_id, "quote": quote})


# think=False plays a model that answers everything correctly; think=True plays one that
# hallucinates three answers (each one fools a different verifier) and phrases one right
# answer with an invented quote.
CONTENT = {
    False: {
        "E901-Q1": answer(75.0, "F0001", QUOTES["Q1"]),
        "E901-Q2": answer("UNKNOWN"),
        "E902-Q1": answer(150, "F0002", QUOTES["Q3"]),
        "E902-Q2": answer(False, "F0002", QUOTES["Q4"]),
    },
    True: {
        "E901-Q1": answer(80.0, "F0001", QUOTES["Q1"]),  # wrong value, real quote
        "E901-Q2": answer(True, "F0001", "Holders receive cash in lieu of every fraction."),
        "E902-Q1": answer(100, "F0002", QUOTES["Q3_wrong"]),  # wrong value, "supported" quote
        "E902-Q2": answer(False, "F0002", "Strike prices stay put by decree."),  # right, bad quote
    },
}
SOURCE = {"E901": "F0001", "E902": "F0002"}


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    (d / "questions").mkdir(parents=True)
    (d / "contexts").mkdir()
    shutil.copy(FIXTURES / "questions.jsonl", d / "questions" / "questions.jsonl")
    ctx = []
    for q in read_jsonl(FIXTURES / "questions.jsonl"):
        memo = SOURCE[q["event_id"]]
        text = (FIXTURES / "text" / f"{memo}.txt").read_text()
        items = [{"source_id": memo, "text": text}]
        ctx.append({"question_id": q["question_id"], "condition": "correct", "items": items})
        ctx.append({"question_id": q["question_id"], "condition": "none", "items": []})
    (d / "contexts" / "e1.jsonl").write_text("\n".join(json.dumps(r) for r in ctx) + "\n")
    return d


@pytest.fixture
def run_dir(tmp_path):
    run = tmp_path / "runs" / "e1" / "e1-dev-x"
    run.mkdir(parents=True)
    rows = []
    for think, by_q in CONTENT.items():
        for qid, content in by_q.items():
            rows.append(
                {"run_id": "e1-dev-x", "question_id": qid, "event_id": qid.split("-")[0],
                 "condition": "correct", "model": "qwen3-8b", "think": think, "seed": 0,
                 "content": content, "finish_reason": "stop", "error": None}
            )  # fmt: skip
    # An unparseable answer and a condition that E3 does not verify.
    rows.append({**rows[0], "question_id": "E902-Q1", "think": False, "seed": 1,
                 "content": "no idea", "event_id": "E902"})  # fmt: skip
    rows.append({**rows[0], "condition": "none"})
    (run / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return run


def verify(run, data_dir, verifiers=("v0", "v1", "v2")):
    return verify_run(run, verifiers=list(verifiers), conditions=["correct"], data_dir=data_dir)


def test_verification_step_never_needs_the_answer_key(run_dir, data_dir):
    assert not (data_dir / "questions" / "answers.jsonl").exists()  # not even present
    out = verify(run_dir, data_dir)
    v = pd.read_parquet(out)
    assert len(v) == 3 * 9 and set(v.verifier) == {"v0", "v1", "v2"}  # 9 verified rows, 3 verifiers
    assert "none" not in set(v.condition)


def test_verdicts(run_dir, data_dir):
    v = pd.read_parquet(verify(run_dir, data_dir))
    keep = {(r.verifier, r.think, r.question_id): r.keep for r in v.itertuples() if r.seed == 0}
    assert all(keep[("v0", t, q)] for t in (False, True) for q in CONTENT[t])
    # V1: invented quotes are caught, and so is a derived answer that does not follow from the
    # (real) rule it quotes. The one hallucination it keeps is a wrong deliverable whose quote
    # genuinely contains that number (the multiplier line): a documented limit of a quote check.
    assert not keep[("v1", True, "E901-Q1")]  # 80 vs the 75 that "divided by 2" gives
    assert keep[("v1", True, "E902-Q1")]
    assert not keep[("v1", True, "E901-Q2")] and not keep[("v1", True, "E902-Q2")]
    # V2: every hallucination is caught. The correct strike_changes answer survives: V2 reads
    # the memo, not the (invented) quote.
    assert not any(keep[("v2", True, q)] for q in ("E901-Q1", "E901-Q2", "E902-Q1"))
    assert keep[("v2", True, "E902-Q2")]
    assert all(keep[("v2", False, q)] for q in ("E901-Q1", "E902-Q1", "E902-Q2"))


def test_unparseable_rows_stay_in_with_keep_true(run_dir, data_dir):
    v = pd.read_parquet(verify(run_dir, data_dir))
    bad = v[(v.seed == 1)]
    assert len(bad) == 3 and bad.keep.all() and (bad.reason == "no parsed answer").all()


def test_unimplemented_verifier_is_rejected(run_dir, data_dir):
    with pytest.raises(ValueError, match="v3"):
        verify(run_dir, data_dir, ("v0", "v3"))


@pytest.fixture
def verified(run_dir, data_dir):
    verify(run_dir, data_dir)
    shutil.copy(FIXTURES / "answers.jsonl", data_dir / "questions" / "answers.jsonl")
    score_run(run_dir, data_dir)
    return load_verified(run_dir)


def test_withheld_answers_become_abstentions_scored_against_the_key(verified):
    v2 = verified[(verified.verifier == "v2") & (verified.seed == 0)]
    row = v2[(v2.question_id == "E901-Q1") & v2.think].iloc[0]
    assert row.correctness_before == "hallucinated" and row.withheld
    assert row.correctness == "over_abstain" and row.answer == '"UNKNOWN"'  # answerable question
    row = v2[(v2.question_id == "E901-Q2") & v2.think].iloc[0]
    assert row.correctness_before == "hallucinated"
    assert row.correctness == "correct_abstain"  # the question was unanswerable
    # V0 changes nothing.
    v0 = verified[verified.verifier == "v0"]
    assert (v0.correctness == v0.correctness_before).all() and not v0.withheld.any()
    # An unparseable answer stays invalid_json under every verifier.
    assert (verified[verified.seed == 1].correctness == "invalid_json").all()


def test_e3_tables_match_hand_counts(verified):
    tables = build_tables(verified, B=100)
    s = tables["summary"].set_index(["think", "verifier", "metric"])["point"]
    # think=True: 3 hallucinated + 1 correct before verification.
    assert s[(True, "v0", "errors_removed_rate")] == 0 and s[(True, "v0", "errors_kept_rate")] == 1
    assert s[(True, "v1", "errors_removed_rate")] == pytest.approx(2 / 3)
    assert s[(True, "v1", "errors_kept_rate")] == pytest.approx(1 / 3)
    assert s[(True, "v1", "false_rejection_rate")] == 1.0  # the right answer had an invented quote
    assert s[(True, "v2", "errors_removed_rate")] == 1.0
    assert s[(True, "v2", "errors_kept_rate")] == 0.0
    assert s[(True, "v2", "false_rejection_rate")] == 0.0
    # Coverage after: V0 keeps all 4 asserted answers, V1 one (the wrong deliverable), V2 one
    # (the right strike_changes answer).
    assert [s[(True, v, "coverage")] for v in ("v0", "v1", "v2")] == [1.0, 0.25, 0.25]
    # think=False: both verifiers keep all three correct answers.
    assert s[(False, "v2", "false_rejection_rate")] == 0.0
    assert s[(False, "v1", "false_rejection_rate")] == 0.0


def test_tables_report_coverage_and_pair_every_verifier_with_v0(verified):
    tables = build_tables(verified, B=100)
    assert set(tables) == {"summary", "by_model", "operating", "paired_vs_v0"}
    by_model = tables["by_model"]
    assert set(by_model.verifier) == {"v0", "v1", "v2"}
    assert {"false_rejection_rate", "errors_removed_rate", "coverage"} <= set(by_model.metric)
    assert set(tables["operating"].verifier) == {"v0", "v1", "v2"}
    paired = tables["paired_vs_v0"]
    assert set(paired.verifier) == {"v1", "v2"} and set(paired.metric) == {
        "coverage",
        "selective_risk",
    }
    assert (paired[paired.metric == "coverage"]["diff"] <= 0).all()  # verifiers can only withhold


def test_risk_coverage_curve_sweeps_v1_and_keeps_v0_v2_points(
    verified, run_dir, data_dir, tmp_path
):
    from optionverify.analysis.e3_report import build_curve, risk_coverage_figure

    curve = build_curve(
        run_dir, verified, operating_threshold=90.0, thresholds=[50, 90, 100],
        conditions=("correct",), data_dir=data_dir, B=200,
    )  # fmt: skip
    assert set(curve["system"]) == {"v0", "v1", "v2"}
    v1 = curve[curve["system"] == "v1"].sort_values("threshold")
    assert list(v1["threshold"]) == [50.0, 90.0, 100.0]
    assert list(v1["operating"]) == [False, True, False]
    assert (v1["coverage"].diff().dropna() <= 1e-9).all()  # stricter threshold, never more kept
    v0 = curve[curve["system"] == "v0"].iloc[0]
    assert v0["coverage"] >= v1["coverage"].max()
    paths = risk_coverage_figure(curve, tmp_path / "fig")
    assert all(p.exists() and p.stat().st_size > 1000 for p in paths)
