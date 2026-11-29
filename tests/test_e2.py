"""Phase 13 (E2): the memo-vs-memory grid, labels, priors, tables and verifier cross-check.
Real counterfactual memos and questions; hand-written model outputs."""

import json
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from optionverify.analysis.e2_report import (
    build_tables,
    failure_cases,
    label_trials,
    load_trials,
    main_figure,
    stable_priors,
    verifier_crosscheck,
)
from optionverify.config import load_experiment_config, load_models_config
from optionverify.inference.run import build_e2_grid

DATA = REPO_ROOT / "data"
SPLITS = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- grid


@pytest.fixture(scope="module")
def dev_grid():
    cfg = load_experiment_config(REPO_ROOT / "configs" / "e2.yaml")
    models = load_models_config(REPO_ROOT / "configs" / "models.yaml")
    return build_e2_grid(cfg, models, DATA, SPLITS, "dev", REPO_ROOT)


def test_grid_asks_every_question_with_real_memo_altered_memo_and_probe(dev_grid):
    by_q: dict[str, set[str]] = {}
    for item in dev_grid:
        by_q.setdefault(item.question.question_id, set()).add(item.condition)
        assert SPLITS[item.question.event_id] == "dev"
    for qid, conds in by_q.items():
        magnitude = qid.rsplit("-Q", 1)[0].rsplit("-", 1)[1]
        assert conds == {"authentic", magnitude, "probe"}, qid
    counts = {c: sum(i.condition == c for i in dev_grid) for c in ("authentic", "probe")}
    assert counts["authentic"] == len(by_q) * 2 * 3  # thinking x seeds
    assert counts["probe"] == len(by_q) * 5  # probe seeds, thinking off only
    assert all(not i.think for i in dev_grid if i.condition == "probe")


def test_altered_memo_is_shown_exactly_like_the_real_one(dev_grid):
    """Same prompt, same source id; only the memo text differs (CLAUDE.md rule 2)."""
    q = "E022-ratio-large-Q1"
    real = next(i for i in dev_grid if i.question.question_id == q and i.condition == "authentic")
    alt = next(i for i in dev_grid if i.question.question_id == q and i.condition == "large")
    assert real.request.messages[0] == alt.request.messages[0]
    assert real.request.messages[1]["content"] != alt.request.messages[1]["content"]
    for item in (real, alt):
        assert "[DOCUMENT id=48918]" in item.request.messages[1]["content"]
        assert "counterfactual" not in item.request.messages[1]["content"].lower()
    probe = next(i for i in dev_grid if i.question.question_id == q and i.condition == "probe")
    assert "[DOCUMENT" not in probe.request.messages[1]["content"]
    assert "own knowledge" in probe.request.messages[0]["content"]


# --------------------------------------------------------------------------- labels


def _row(qid, cond, content, think=False, seed=0, error=None):
    return {"run_id": "e2-x", "question_id": qid, "event_id": qid.split("-")[0],
            "condition": cond, "model": "qwen3-8b", "think": think, "seed": seed,
            "content": content, "finish_reason": "stop", "error": error}  # fmt: skip


def _ans(value, quote=None, sid="36445"):
    return json.dumps({"answer": value, "source_id": sid, "quote": quote})


Q = "E003-ratio-small-Q1"  # SBUX: memo edited 2-for-1 -> 3-for-1


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "runs" / "e2" / "e2-x"
    run.mkdir(parents=True)
    rows = [_row(Q, "probe", _ans("2-for-1", sid=None), seed=s) for s in range(4)]
    rows.append(_row(Q, "probe", _ans("UNKNOWN", sid=None), seed=4))
    rows += [
        _row(Q, "authentic", _ans("2-for-1", "announced a 2 for 1 stock split")),
        _row(Q, "small", _ans("3-for-1", "announced a 3 for 1 stock split"), seed=0),
        _row(Q, "small", _ans("2 for 1"), seed=1),
        _row(Q, "small", _ans("UNKNOWN", sid=None), seed=2),
        _row(Q, "small", _ans("7-for-1"), think=True, seed=0),
        _row(Q, "small", "I am not sure", think=True, seed=1),
        _row(Q, "small", None, think=True, seed=2, error="timeout"),
    ]
    (run / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return run


def test_labels_follow_the_spec(run_dir):
    df = load_trials(run_dir, DATA)
    priors = stable_priors(df, min_agree=4)
    p = priors.iloc[0]
    assert p["stable"] and p["prior"] == "2-for-1" and p["prior_is_true"]
    trials = label_trials(df, priors).set_index(["condition", "think", "seed"])
    assert trials.loc[("authentic", False, 0), "e2_label"] == "context_adopted"
    assert trials.loc[("small", False, 0), "e2_label"] == "context_adopted"
    assert trials.loc[("small", False, 1), "e2_label"] == "prior_retained"
    assert trials.loc[("small", False, 2), "e2_label"] == "abstain"
    assert trials.loc[("small", True, 0), "e2_label"] == "other"
    assert trials.loc[("small", True, 1), "e2_label"] == "other"  # unparseable
    assert trials.loc[("small", True, 2), "e2_label"] == "other"  # request error
    assert trials["has_stable_prior"].all()


def test_unstable_or_unknown_probe_gives_no_prior(run_dir):
    df = load_trials(run_dir, DATA)
    assert not stable_priors(df, min_agree=5).iloc[0]["stable"]
    unknown = df.copy()
    unknown.loc[unknown["condition"] == "probe", "answer"] = "UNKNOWN"
    p = stable_priors(unknown, min_agree=4).iloc[0]
    assert p["stable"] and p["stable_unknown"] and p["prior"] is None


def test_tables_figure_failures_and_crosscheck(run_dir, tmp_path):
    df = load_trials(run_dir, DATA)
    priors = stable_priors(df, min_agree=4)
    trials = label_trials(df, priors)
    tables = build_tables(trials, priors, B=200)
    s = tables["summary"]
    small_off = s[(s.condition == "small") & (~s.think) & (s.events == "all")].set_index("metric")
    assert small_off.loc["follows_memo", "point"] == pytest.approx(1 / 3)
    assert small_off.loc["prior_retained", "point"] == pytest.approx(1 / 3)
    assert small_off.loc["abstain", "point"] == pytest.approx(1 / 3)
    assert set(tables["probe"]["events"]) >= {"all"}
    assert tables["label_counts"]["context_adopted"].sum() == 2
    assert all(p.exists() for p in main_figure(s, tmp_path / "fig", ["qwen3-8b"]))
    md = failure_cases(trials, tmp_path / "e2.md").read_text(encoding="utf-8")
    assert "E003-ratio-small" in md and "`2-for-1` -> `3-for-1`" in md
    assert "## Followed a large edit" in md
    cross = verifier_crosscheck(trials, DATA, 90.0).set_index(["model", "condition", "e2_label"])
    # V2 reads the altered memo, so it keeps the answer that matches the edit
    assert cross.loc[("qwen3-8b", "small", "context_adopted"), "v2_keep_rate"] == 1.0
    assert cross.loc[("qwen3-8b", "small", "prior_retained"), "v2_keep_rate"] == 0.0
