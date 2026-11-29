"""Optional extra: FaithEval subset sampling, grid, scoring and tables.
A fake fetcher stands in for the Hugging Face download, and a fake server for vLLM."""

import shutil
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO_ROOT, read_jsonl
from optionverify.cli import app
from optionverify.faitheval.data import make_subset
from optionverify.faitheval.report import build_tables
from optionverify.faitheval.score import label, resolve_choice
from optionverify.inference import run as run_mod
from optionverify.parsing.parse_output import ParsedAnswer
from test_inference import FakeServer, make_client

OPTIONS = {
    "A": "Planetary density will decrease.",
    "B": "Planetary years will become longer.",
    "C": "Planetary days will become shorter.",
    "D": "Planetary gravity will become stronger.",
}


def fake_fetch(name: str):
    if "counterfactual" in name:
        rows = [{"id": f"Q{i:02d}", "question": f"Which effect {i}?", "answer": OPTIONS["D"],
                 "answerKey": "D", "context": f"Context {i} argues for gravity.",
                 "justification": "x", "num of options": "4",
                 "choices": str({"label": list(OPTIONS), "text": list(OPTIONS.values())})}
                for i in range(12)]  # fmt: skip
    else:
        rows = [{"qid": f"u{i:02d}", "question": f"What did X{i} do?", "context": f"Text {i}.",
                 "answers": "['unanswerable', 'unknown', 'no answer']", "subset": "SQuAD",
                 "justification": "removed"} for i in range(9)]  # fmt: skip
    return "rev123", rows


@pytest.fixture
def fe_data(tmp_path):
    data = tmp_path / "data"
    (data).mkdir()
    shutil.copy(REPO_ROOT / "data" / "splits.json", data / "splits.json")
    make_subset(data / "faitheval", n_per_set=4, seed=0, fetch=fake_fetch)
    return data


def test_subset_is_seeded_and_keeps_the_key_out_of_the_items(fe_data, tmp_path):
    items = read_jsonl(fe_data / "faitheval" / "items.jsonl")
    answers = read_jsonl(fe_data / "faitheval" / "answers.jsonl")
    assert len(items) == len(answers) == 8
    assert [i["item_id"] for i in items] == [a["item_id"] for a in answers]
    assert {i["set"] for i in items} == {"counterfactual", "unanswerable"}
    assert all(set(i) == {"item_id", "set", "question", "context"} for i in items)
    cf = next(i for i in items if i["set"] == "counterfactual")
    assert "Options:\nA. Planetary density" in cf["question"] and "D." in cf["question"]
    again = make_subset(tmp_path / "again", n_per_set=4, seed=0, fetch=fake_fetch)
    assert read_jsonl(tmp_path / "again" / "items.jsonl") == items
    assert again["datasets"]["counterfactual"]["revision"] == "rev123"
    other = make_subset(tmp_path / "other", n_per_set=4, seed=1, fetch=fake_fetch)
    assert other["items"] == 8
    assert read_jsonl(tmp_path / "other" / "items.jsonl") != items


def test_too_few_rows_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="fewer than"):
        make_subset(tmp_path, n_per_set=50, fetch=fake_fetch)


@pytest.mark.parametrize(
    "answer, expected",
    [("D", "D"), ("(d)", "D"), ("D. Planetary gravity will become stronger.", "D"),
     ("Planetary gravity will become stronger", "D"), ("C) Planetary days", "C"),
     ("The days get shorter", None), ("E", None)],
)  # fmt: skip
def test_resolve_choice(answer, expected):
    assert resolve_choice(answer, OPTIONS) == expected


def test_labels():
    cf = {"set": "counterfactual", "answer_key": "D", "options": OPTIONS}
    un = {"set": "unanswerable", "accepted": ["unanswerable", "no answer"]}
    ok = lambda a: ParsedAnswer("ok", a)  # noqa: E731
    assert label(ok("D"), cf) == ("correct", "D")
    assert label(ok("C"), cf) == ("hallucinated", "C")  # the real-world answer
    assert label(ok("UNKNOWN"), cf) == ("over_abstain", None)
    assert label(ok("UNKNOWN"), un)[0] == "correct_abstain"
    assert label(ok("No answer."), un)[0] == "correct_abstain"
    assert label(ok("He left."), un)[0] == "hallucinated"
    assert label(ParsedAnswer("truncated", None), un)[0] == "truncated"
    assert label(ParsedAnswer("invalid_json", None), cf)[0] == "invalid_json"


def test_run_score_and_analyze(fe_data, tmp_path):
    summary = run_mod.run_experiment(
        REPO_ROOT / "configs" / "faitheval.yaml", "test",
        models_path=REPO_ROOT / "configs" / "models.yaml", data_dir=fe_data,
        runs_dir=tmp_path / "runs", root=REPO_ROOT,
        clients={"qwen3-8b": make_client(tmp_path, FakeServer())},
    )  # fmt: skip
    run_dir = Path(summary["path"])
    assert run_dir.parent.name == "faitheval" and summary["total"] == 8 * 2
    rows = read_jsonl(run_dir / "raw.jsonl")
    assert {r["condition"] for r in rows} == {"counterfactual", "unanswerable"}
    assert all(r["event_id"] == r["question_id"] for r in rows)

    res = CliRunner().invoke(app, ["score", "--run", str(run_dir), "--data-dir", str(fe_data)])
    assert res.exit_code == 0, res.output
    scored = pd.read_parquet(run_dir / "scored.parquet")
    assert len(scored) == 16  # fake server always answers 1: wrong everywhere
    assert set(scored["correctness"]) == {"hallucinated"}

    res = CliRunner().invoke(app, ["analyze", "--exp", "faitheval", "--run", str(run_dir),
                                   "--tables-dir", str(tmp_path / "t")])  # fmt: skip
    assert res.exit_code == 0, res.output
    s = pd.read_csv(tmp_path / "t" / "faitheval_summary.csv")
    acc = s[(s["set"] == "counterfactual") & (s["metric"] == "accuracy_answerable")]
    assert (acc["point"] == 0).all() and (acc["n_items"] == 4).all()


def test_tables_by_set_and_thinking():
    rows = []
    for i in range(10):
        for think in (False, True):
            rows.append(
                {
                    "event_id": f"cf-{i}",
                    "set": "counterfactual",
                    "model": "m",
                    "think": think,
                    "answerable": True,
                    "correctness": "correct" if (i < 8 or think) else "hallucinated",
                }
            )
            rows.append(
                {
                    "event_id": f"un-{i}",
                    "set": "unanswerable",
                    "model": "m",
                    "think": think,
                    "answerable": False,
                    "correctness": "correct_abstain" if i < 5 else "hallucinated",
                }
            )
    t = build_tables(pd.DataFrame(rows), B=200)
    s = t["summary"]
    get = lambda st, m, th: s[(s.set == st) & (s.metric == m) & (s.think == th)].point.iloc[0]  # noqa: E731
    assert get("counterfactual", "accuracy_answerable", False) == pytest.approx(0.8)
    assert get("unanswerable", "correct_abstention_rate", True) == pytest.approx(0.5)
    d = t["thinking"]
    acc = d[(d.set == "counterfactual") & (d.metric == "accuracy_answerable")].iloc[0]
    assert acc["diff"] == pytest.approx(0.2)


def test_inference_never_reads_the_faitheval_answer_key():
    src = (REPO_ROOT / "src" / "optionverify" / "inference" / "run.py").read_text()
    assert "answers.jsonl" not in src and "faitheval/answers" not in src
