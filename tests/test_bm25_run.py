"""Phase 12 add-on: the BM25 end-to-end grid, scoring its rows, and the miss/error breakdown.
Real questions and memos; a fake server for the run; hand-built rows for the breakdown."""

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO_ROOT, read_jsonl
from optionverify.analysis.bm25_report import build_tables, load_bm25
from optionverify.cli import app
from optionverify.config import load_experiment_config
from optionverify.contexts.bm25 import TOP_K, MemoIndex
from optionverify.contexts.build import load_corpus
from optionverify.inference import run as run_mod
from optionverify.scoring.score import score_run
from test_inference import FakeServer, make_client

DATA = REPO_ROOT / "data"
CONFIG = REPO_ROOT / "configs" / "e1_bm25.yaml"


def test_config_is_e1_with_only_the_bm25_level_on_8b():
    cfg = load_experiment_config(CONFIG)
    e1 = load_experiment_config(REPO_ROOT / "configs" / "e1.yaml")
    assert cfg.experiment == "e1" and [e.value for e in cfg.evidence] == ["bm25"]
    assert cfg.models == ["qwen3-8b"] and cfg.thinking == [False, True] and cfg.seeds == [0, 1, 2]
    for field in ("prompt_system", "prompt_user", "closed_book_system"):
        assert getattr(cfg, field) == getattr(e1, field)


def test_bm25_contexts_are_the_top_k_from_the_question_text_alone():
    questions = run_mod.read_questions(DATA / "questions" / "questions.jsonl")[:5]
    contexts = run_mod.bm25_contexts(questions, DATA)
    corpus = load_corpus(DATA)
    index = MemoIndex(corpus.texts)
    for q in questions:
        items = contexts[(q.question_id, "bm25")]
        assert [i.source_id for i in items] == index.retrieve(q.text, TOP_K)
        assert all(i.text == corpus.texts[i.source_id] for i in items)


@pytest.fixture
def bm25_run(tmp_path):
    summary = run_mod.run_experiment(
        CONFIG, "dev", models_path=REPO_ROOT / "configs" / "models.yaml", data_dir=DATA,
        runs_dir=tmp_path / "runs", root=REPO_ROOT, limit=3,
        clients={"qwen3-8b": make_client(tmp_path, FakeServer())},
    )  # fmt: skip
    run_dir = Path(summary["path"])
    score_run(run_dir, DATA)
    return summary, run_dir


def test_run_lands_in_e1_with_retrieved_ids_and_scores(bm25_run):
    summary, run_dir = bm25_run
    assert run_dir.parent.name == "e1" and summary["total"] == 3 * 2 * 3
    rows = read_jsonl(run_dir / "raw.jsonl")
    assert {r["condition"] for r in rows} == {"bm25"}
    assert all(len(r["context_source_ids"]) == TOP_K for r in rows)
    scored = pd.read_parquet(run_dir / "scored.parquet")
    assert len(scored) == 18 and set(scored["condition"]) == {"bm25"}


def test_e1_rows_still_carry_no_context_ids(tmp_path):
    """The other levels keep reading the frozen contexts file; their rows are unchanged."""
    cfg = (REPO_ROOT / "configs" / "e1.yaml").read_text().replace(
        "models: [qwen3-8b, qwen3-32b]", "models: [qwen3-8b]")  # fmt: skip
    p = tmp_path / "e1.yaml"
    p.write_text(cfg)
    s = run_mod.run_experiment(
        p, "dev", models_path=REPO_ROOT / "configs" / "models.yaml", data_dir=DATA,
        runs_dir=tmp_path / "runs", root=REPO_ROOT, limit=1,
        clients={"qwen3-8b": make_client(tmp_path, FakeServer())},
    )  # fmt: skip
    assert all("context_source_ids" not in r for r in read_jsonl(Path(s["path"]) / "raw.jsonl"))


def test_load_marks_whether_the_event_memo_was_retrieved(bm25_run):
    _, run_dir = bm25_run
    df = load_bm25(run_dir, DATA)
    memo = load_corpus(DATA).correct_memo
    for _, r in df.iterrows():
        assert r["retrieved"] == (memo[r["event_id"]] in r["context_source_ids"])


def test_cli_writes_tables_with_and_without_oracle(bm25_run, tmp_path):
    _, run_dir = bm25_run
    out = tmp_path / "tables"
    res = CliRunner().invoke(app, ["bm25-report", "--run", str(run_dir), "--out-dir", str(out)])
    assert res.exit_code == 0, res.output
    assert {p.name for p in out.iterdir()} == {"e1_bm25_summary.csv", "e1_bm25_errors.csv"}
    res = CliRunner().invoke(app, ["bm25-report", "--run", str(run_dir), "--oracle",
                                   str(run_dir), "--out-dir", str(out)])  # fmt: skip
    assert res.exit_code == 0, res.output  # no `correct` rows in the oracle: empty table
    assert (out / "e1_bm25_vs_oracle.csv").exists()


# --------------------------------------------------------------------------- breakdown


def rows(spec: list[tuple[bool, str]], n_events: int = 6, condition: str = "bm25") -> pd.DataFrame:
    """spec: (retrieved, correctness) per question, repeated for each event."""
    out = []
    for e in range(n_events):
        for i, (hit, label) in enumerate(spec):
            out.append({"question_id": f"E{e:03d}-Q{i}", "event_id": f"E{e:03d}",
                        "model": "qwen3-8b", "think": False, "seed": 0, "condition": condition,
                        "correctness": label, "answerable": label != "correct_abstain",
                        "support": "n/a", "retrieved": hit})  # fmt: skip
    return pd.DataFrame(out)


def metric(tables, table: str, name: str) -> pd.Series:
    t = tables[table]
    return t[t["metric"] == name].iloc[0]


def test_errors_split_into_retrieval_misses_and_generation_errors():
    df = rows([
        (True, "correct"), (True, "correct_abstain"), (True, "hallucinated"),
        (False, "hallucinated"), (False, "over_abstain"),
    ])  # fmt: skip
    t = build_tables(df, B=200)
    assert metric(t, "summary", "recall_at_5")["point"] == pytest.approx(3 / 5)
    assert metric(t, "errors", "error_rate")["point"] == pytest.approx(3 / 5)
    miss = metric(t, "errors", "retrieval_miss_share")
    assert miss["point"] == pytest.approx(2 / 3) and miss["n_errors"] == 18
    assert miss["n_retrieval_miss"] == 12
    assert metric(t, "errors", "generation_error_share")["point"] == pytest.approx(1 / 3)
    assert metric(t, "errors", "hallucination_miss_share")["point"] == pytest.approx(1 / 2)
    assert metric(t, "errors", "error_rate_when_retrieved")["point"] == pytest.approx(1 / 3)
    assert metric(t, "errors", "error_rate_when_missed")["point"] == pytest.approx(1.0)


def test_vs_oracle_is_paired_on_the_same_questions():
    df = rows([(True, "correct"), (False, "hallucinated")])
    oracle = pd.concat([
        rows([(True, "correct"), (True, "correct")], condition="correct"),
        rows([(True, "hallucinated")] * 2, n_events=3, condition="correct+4"),  # ignored
    ]).drop(columns="retrieved")  # fmt: skip
    t = build_tables(df, oracle, B=200)
    h = t["vs_oracle"][t["vs_oracle"]["metric"] == "hallucination_rate"].iloc[0]
    assert h["diff"] == pytest.approx(0.5) and h["n_events"] == 6
