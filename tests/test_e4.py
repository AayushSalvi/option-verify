"""Phase 15 (E4): the prompt-wording grid, scoring its rows, and the matched-coverage report.
Real questions and memos; a fake server for the run; hand-built scored rows for the tables."""

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO_ROOT, read_jsonl
from optionverify.analysis.e4_report import (
    MATCH_MARGIN,
    PROMPTS,
    build_tables,
    load_scored,
    main_figure,
    verdict,
)
from optionverify.cli import app
from optionverify.config import load_experiment_config, load_models_config
from optionverify.inference import run as run_mod
from optionverify.scoring.score import score_run
from test_inference import FakeServer, make_client

DATA = REPO_ROOT / "data"
SPLITS = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))
MODELS = load_models_config(REPO_ROOT / "configs" / "models.yaml")


# --------------------------------------------------------------------------- grid


@pytest.fixture(scope="module")
def dev_grid():
    cfg = load_experiment_config(REPO_ROOT / "configs" / "e4.yaml")
    contexts = run_mod.read_contexts(DATA / "contexts" / "e1.jsonl")
    questions = run_mod.read_questions(DATA / "questions" / "questions.jsonl")
    return run_mod.build_e4_grid(cfg, MODELS, questions, contexts, SPLITS, "dev", REPO_ROOT)


def test_grid_is_questions_x_prompts_x_thinking_x_seeds(dev_grid):
    qids = {i.question.question_id for i in dev_grid}
    assert {SPLITS[i.question.event_id] for i in dev_grid} == {"dev"}
    assert len(dev_grid) == len(qids) * 3 * 2 * 3  # prompts x thinking x seeds, one model
    assert {i.condition for i in dev_grid} == set(PROMPTS)
    assert {i.model_key for i in dev_grid} == {"qwen3-8b"}


def test_prompts_differ_only_in_the_system_prompt(dev_grid):
    """Same documents and question under every prompt; the system prompt is the prompt file."""
    cfg = load_experiment_config(REPO_ROOT / "configs" / "e4.yaml")
    qid = dev_grid[0].question.question_id
    cells = {i.condition: i for i in dev_grid if i.question.question_id == qid}
    users = {c.request.messages[1]["content"] for c in cells.values()}
    assert len(users) == 1
    for prompt, cell in cells.items():
        expected = (REPO_ROOT / cfg.prompts[prompt]).read_text(encoding="utf-8").strip()
        assert cell.request.messages[0]["content"] == expected


def test_documents_are_the_e1_correct_memo(dev_grid):
    e1 = load_experiment_config(REPO_ROOT / "configs" / "e1.yaml")
    contexts = run_mod.read_contexts(DATA / "contexts" / "e1.jsonl")
    for item in dev_grid[:12]:
        docs = contexts[(item.question.question_id, "correct")]
        assert item.context_source_ids == tuple(d.source_id for d in docs)
        e1_msgs = run_mod.render_messages(e1, "correct", docs, item.question.text, REPO_ROOT)
        assert item.request.messages[1] == e1_msgs[1]


def test_closed_book_or_several_evidence_levels_are_refused(tmp_path):
    contexts = run_mod.read_contexts(DATA / "contexts" / "e1.jsonl")
    questions = run_mod.read_questions(DATA / "questions" / "questions.jsonl")
    base = (REPO_ROOT / "configs" / "e4.yaml").read_text(encoding="utf-8")
    for evidence in ("[none]", "[correct, correct+4]"):
        p = tmp_path / "e4.yaml"
        p.write_text(base.replace("evidence: [correct]", f"evidence: {evidence}"))
        cfg = load_experiment_config(p)
        with pytest.raises(ValueError, match="exactly one with-memo"):
            run_mod.build_e4_grid(cfg, MODELS, questions, contexts, SPLITS, "dev", REPO_ROOT)


# --------------------------------------------------------------------------- run + score


@pytest.fixture
def e4_run(tmp_path):
    """Two dev questions through `run_experiment` and `score_run`; every answer is 1."""
    runs = tmp_path / "runs"
    summary = run_mod.run_experiment(
        REPO_ROOT / "configs" / "e4.yaml", "dev",
        models_path=REPO_ROOT / "configs" / "models.yaml", data_dir=DATA, runs_dir=runs,
        root=REPO_ROOT, limit=2, clients={"qwen3-8b": make_client(tmp_path, FakeServer())},
    )  # fmt: skip
    run_dir = Path(summary["path"])
    score_run(run_dir, DATA)
    return summary, run_dir


def test_run_rows_carry_prompt_and_documents(e4_run):
    summary, run_dir = e4_run
    assert run_dir.parent.name == "e4"
    assert summary["total"] == 2 * 3 * 2 * 3 and summary["errors"] == 0
    rows = read_jsonl(run_dir / "raw.jsonl")
    assert {r["condition"] for r in rows} == set(PROMPTS)
    assert all(r["context_source_ids"] for r in rows)


def test_score_rebuilds_documents_without_an_e4_contexts_file(e4_run):
    _, run_dir = e4_run
    assert not (DATA / "contexts" / "e4.jsonl").exists()
    scored = pd.read_parquet(run_dir / "scored.parquet")
    assert len(scored) == 36 and set(scored["condition"]) == set(PROMPTS)
    answered = scored[scored["correctness"].isin(["correct", "hallucinated"])]
    assert len(answered) and (answered["support"] != "n/a").all()


def test_rerun_hits_the_cache(e4_run, tmp_path):
    first, _ = e4_run
    server = FakeServer()
    again = run_mod.run_experiment(
        REPO_ROOT / "configs" / "e4.yaml", "dev",
        models_path=REPO_ROOT / "configs" / "models.yaml", data_dir=DATA,
        runs_dir=tmp_path / "runs", root=REPO_ROOT, limit=2,
        clients={"qwen3-8b": make_client(tmp_path, server)},
    )  # fmt: skip
    assert again["run_id"] == first["run_id"] and server.calls == []


def test_analyze_cli_writes_tables_figure_and_cases(e4_run, tmp_path):
    _, run_dir = e4_run
    out = tmp_path / "results"
    result = CliRunner().invoke(app, [
        "analyze", "--exp", "e4", "--run", str(run_dir),
        "--tables-dir", str(out / "tables"), "--figures-dir", str(out / "figures"),
        "--failures-dir", str(out / "failures"),
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    for name in ("summary", "paired", "thinking"):
        assert (out / "tables" / f"e4_{name}.csv").exists()
    assert (out / "figures" / "e4_main.pdf").exists() and (out / "figures" / "e4_main.png").exists()
    assert (out / "failures" / "e4.md").read_text().startswith("# E4 failure cases")


# --------------------------------------------------------------------------- report


def scored_rows(spec: dict[str, tuple[int, int, int]], n_events: int = 10) -> pd.DataFrame:
    """spec: prompt -> (correct, hallucinated, abstained) per event, thinking off and on alike.
    All questions answerable, so abstaining is over-abstention."""
    rows = []
    for e in range(n_events):
        for prompt, (n_ok, n_bad, n_abs) in spec.items():
            labels = ["correct"] * n_ok + ["hallucinated"] * n_bad + ["over_abstain"] * n_abs
            for think in (False, True):
                for i, label in enumerate(labels):
                    rows.append({
                        "question_id": f"E{e:03d}-Q{i}", "event_id": f"E{e:03d}",
                        "model": "qwen3-8b", "think": think, "seed": 0, "condition": prompt,
                        "correctness": label, "answerable": True,
                        "support": "n/a" if label == "over_abstain" else "supported",
                    })  # fmt: skip
    return pd.DataFrame(rows)


def read_back(df: pd.DataFrame, tmp_path: Path) -> pd.DataFrame:
    d = tmp_path / "run"
    d.mkdir(exist_ok=True)
    df.to_parquet(d / "scored.parquet", index=False)
    return load_scored([d])


def paired_row(tables, a: str, b: str, metric: str = "selective_risk") -> pd.Series:
    p = tables["paired"]
    return p[(p["a"] == a) & (p["b"] == b) & (p["metric"] == metric) & ~p["think"]].iloc[0]


def test_lower_risk_at_the_same_coverage_wins(tmp_path):
    df = read_back(scored_rows({
        "p1_direct": (6, 4, 0),        # coverage 100%, risk 40%
        "p2_cautious": (7, 2, 1),      # coverage 90%, risk 22%
        "p3_quote_first": (9, 0, 1),   # coverage 90%, risk 0%
    }), tmp_path)  # fmt: skip
    tables = build_tables(df, B=500)
    primary = paired_row(tables, "p3_quote_first", "p2_cautious")
    assert primary["matched_coverage"] and primary["verdict"] == "a lower risk"
    assert primary["diff"] == pytest.approx(0 - 2 / 9)


def test_lower_risk_from_refusing_more_is_not_a_win(tmp_path):
    df = read_back(scored_rows({
        "p1_direct": (6, 4, 0),        # coverage 100%, risk 40%
        "p2_cautious": (4, 0, 6),      # coverage 40%, risk 0%: just refuses
    }), tmp_path)  # fmt: skip
    tables = build_tables(df, B=500)
    row = paired_row(tables, "p2_cautious", "p1_direct")
    assert row["diff"] < 0
    assert not row["matched_coverage"] and row["verdict"] == "coverage not matched"
    cov = paired_row(tables, "p2_cautious", "p1_direct", "coverage")
    assert cov["diff"] == pytest.approx(-0.6) and cov["verdict"] == row["verdict"]


def test_summary_and_thinking_tables(tmp_path):
    df = read_back(scored_rows({p: (8, 1, 1) for p in PROMPTS}), tmp_path)
    tables = build_tables(df, B=200)
    s = tables["summary"]
    assert set(s["prompt"]) == set(PROMPTS) and set(s["think"]) == {False, True}
    cov = s[(s["metric"] == "coverage") & (s["prompt"] == "p1_direct") & ~s["think"]].iloc[0]
    assert cov["point"] == pytest.approx(0.9) and cov["n_events"] == 10
    t = tables["thinking"]
    assert len(t) == 3 * 4 and t["diff"].abs().max() == pytest.approx(0)  # identical by design
    assert len(tables["paired"]) == 2 * 3 * 4  # thinking x pairs x metrics


def test_verdict_rules():
    assert verdict(-0.2, -0.05, True) == "a lower risk"
    assert verdict(0.01, 0.1, True) == "a higher risk"
    assert verdict(-0.1, 0.1, True) == "no clear difference"
    assert verdict(-0.3, -0.2, False) == "coverage not matched"
    assert MATCH_MARGIN == 0.05  # fixed before any E4 output; changing it needs a FREEZE note


def test_load_scored_rejects_non_e4_rows(tmp_path):
    df = scored_rows({"correct": (1, 0, 0)}, n_events=1)
    d = tmp_path / "run"
    d.mkdir()
    df.to_parquet(d / "scored.parquet", index=False)
    with pytest.raises(ValueError, match="not E4 prompt names"):
        load_scored([d])


def test_figure_handles_a_missing_cell(tmp_path):
    df = read_back(scored_rows({"p1_direct": (6, 4, 0), "p3_quote_first": (9, 0, 1)}), tmp_path)
    paths = main_figure(build_tables(df, B=100)["summary"], tmp_path / "fig")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
