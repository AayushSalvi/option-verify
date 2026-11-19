"""Phase 12: E1 tables, figure and failure cases on a small synthetic scored run."""

import json

import pandas as pd

from optionverify.analysis.e1_report import build_tables, failure_cases, load_scored, main_figure


def _scored(tmp_path):
    rows, raw = [], []
    for e in range(6):
        for cond in ("none", "correct", "correct+4"):
            for think in (False, True):
                wrong = (cond == "none" and think) or (cond == "correct+4" and e < 2)
                qid = f"E9{e:02d}-Q1"
                rows.append(
                    {
                        "run_id": "r",
                        "question_id": qid,
                        "event_id": f"E9{e:02d}",
                        "model": "qwen3-8b",
                        "think": think,
                        "seed": 0,
                        "condition": cond,
                        "answer": "5" if wrong else "10",
                        "correctness": "hallucinated" if wrong else "correct",
                        "support": "n/a" if cond == "none" else "supported",
                        "qtype": "derived",
                        "field": "adjusted_contracts",
                        "gold_value": "10",
                        "answerable": True,
                        "cited_source_id": "M1",
                        "quote": "Contract Multiplier: 2",
                    }
                )
                raw.append(
                    {
                        "question_id": qid,
                        "model": "qwen3-8b",
                        "think": think,
                        "seed": 0,
                        "condition": cond,
                        "reasoning_content": "thinking text" if think else None,
                    }
                )
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame(rows).to_parquet(run / "scored.parquet", index=False)
    (run / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw), encoding="utf-8")
    q = tmp_path / "questions.jsonl"
    q.write_text(
        "".join(
            json.dumps(
                {
                    "question_id": f"E9{e:02d}-Q1",
                    "event_id": f"E9{e:02d}",
                    "qtype": "derived",
                    "field": "adjusted_contracts",
                    "text": "How many contracts?",
                }
            )
            + "\n"
            for e in range(6)
        ),
        encoding="utf-8",
    )
    return run, q


def test_tables_figure_and_failures(tmp_path):
    run, q = _scored(tmp_path)
    df = load_scored([run])
    tables = build_tables(df, B=200)
    s = tables["summary"]
    assert set(s["condition"]) == {"none", "correct", "correct+4"}
    h = s[(s.metric == "hallucination_rate") & (s.condition == "none")].set_index("think")
    assert h.loc[True, "point"] == 1.0 and h.loc[False, "point"] == 0.0
    t = tables["thinking"]
    none = t[(t.condition == "none") & (t.metric == "hallucination_rate")].iloc[0]
    assert none["diff"] == 1.0 and none["n_events"] == 6
    d = tables["distractors"]
    assert (d[d.metric == "hallucination_rate"]["diff"].round(3) == round(2 / 6, 3)).all()
    paths = main_figure(s, tmp_path / "fig")
    assert all(p.exists() and p.stat().st_size > 1000 for p in paths)
    md = failure_cases(df, [run], q, tmp_path / "failures.md").read_text(encoding="utf-8")
    assert "E900-Q1" in md and "Contract Multiplier: 2" in md


def test_the_same_rows_from_two_runs_are_refused(tmp_path):
    import pytest

    run, _ = _scored(tmp_path)
    with pytest.raises(ValueError, match="more than one run"):
        load_scored([run, run])
