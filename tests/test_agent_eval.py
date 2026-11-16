"""Agent eval runner, agent-row scoring, tool-use metrics and the agent-vs-single-pass report."""

import json
import shutil

import pandas as pd
import pytest

pytest.importorskip("langgraph")

from conftest import FIXTURES, read_jsonl  # noqa: E402
from optionverify.agent.eval import run_agent_eval  # noqa: E402
from optionverify.agent.llm import AssistantMessage, ToolCall  # noqa: E402
from optionverify.agent.run import make_toolbox  # noqa: E402
from optionverify.analysis import agent_metrics  # noqa: E402
from optionverify.analysis.agent_report import build_report, write_report  # noqa: E402
from optionverify.analysis.bootstrap import bootstrap_ci  # noqa: E402
from optionverify.schemas import Question  # noqa: E402
from optionverify.scoring.score import score_run  # noqa: E402

PROMPT = "You are a test agent."
QUESTIONS = [Question.model_validate(r) for r in read_jsonl(FIXTURES / "questions.jsonl")]


def j(answer, source_id=None, quote=None):
    return AssistantMessage(json.dumps({"answer": answer, "source_id": source_id, "quote": quote}))


class DemoLLM:
    """Stateless stand-in for the model: reads the question from the prompt and the tool
    results from the transcript, so it is safe to share across worker threads."""

    def chat(self, messages, tools):
        question = messages[1]["content"].rsplit("Question: ", 1)[1]
        used_tool = any(m["role"] == "tool" for m in messages)
        if "adjusted strike" in question:
            if not used_tool:
                args = {"strike": 150, "rule": "divide by 2"}
                return AssistantMessage(None, [ToolCall("c1", "adjusted_strike", args)])
            return j(75.0, "F0001", "Strike prices will be divided by 2.")
        if "cash in lieu" in question:
            return j("UNKNOWN")
        if "how many shares" in question:
            q = "New Deliverable Per Contract: 150 ABCD Industries Corp. Common Shares"
            return j(150, "F0002", q)
        return j(False, "F0002", "Strike Prices: No change")


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    (d / "questions").mkdir(parents=True)
    (d / "text").mkdir()
    (d / "distractors" / "text").mkdir(parents=True)
    for name in ("questions", "answers"):
        shutil.copy(FIXTURES / f"{name}.jsonl", d / "questions" / f"{name}.jsonl")
    shutil.copy(FIXTURES / "events.csv", d / "events.csv")
    for p in (FIXTURES / "text").glob("F*.txt"):
        shutil.copy(p, d / "text" / p.name)
    (d / "distractors" / "index.csv").write_text(
        "memo_id,ticker,event_type,memo_date,distractor_kind,for_event_id\n"
    )
    return d


def run(data_dir, tmp_path, llm_factory=lambda seed: DemoLLM(), seeds=(0, 1), **kw):
    toolbox = make_toolbox(data_dir)
    return run_agent_eval(
        QUESTIONS, llm_factory, toolbox, model_key="demo", think=False, seeds=list(seeds),
        split="dev", runs_dir=tmp_path / "runs", system_prompt=PROMPT, concurrency=3, **kw,
    )  # fmt: skip


def test_runner_writes_e1_shaped_rows(data_dir, tmp_path):
    s = run(data_dir, tmp_path)
    assert s["total"] == s["new"] == 8 and s["errors"] == 0
    rows = read_jsonl(tmp_path / "runs" / "agent" / s["run_id"] / "raw.jsonl")
    assert [r["question_id"] for r in rows][:2] == ["E901-Q1", "E901-Q1"]  # grid order
    assert all(r["condition"] == "agent" and r["finish_reason"] == "stop" for r in rows)
    assert {"content", "status", "steps", "tool_calls", "context_source_ids"} <= set(rows[0])
    assert (tmp_path / "runs" / "agent" / s["run_id"] / "trace.jsonl").exists()
    q1 = next(r for r in rows if r["question_id"] == "E901-Q1")
    assert q1["tool_calls"][0]["result"] == {"result": 75.0}


def test_rerun_resumes_and_makes_no_new_calls(data_dir, tmp_path):
    run(data_dir, tmp_path)

    def boom(seed):
        raise AssertionError("should not be called")

    s2 = run(data_dir, tmp_path, llm_factory=boom)
    assert s2["new"] == 0 and s2["errors"] == 0


def test_crashes_are_kept_as_error_rows_and_retried_next_time(data_dir, tmp_path):
    def bad(seed):
        raise RuntimeError("server down")

    s = run(data_dir, tmp_path, llm_factory=bad, seeds=(0,))
    assert s["errors"] == 4 == s["total"]
    rows = read_jsonl(tmp_path / "runs" / "agent" / s["run_id"] / "raw.jsonl")
    assert all("RuntimeError" in r["error"] for r in rows)
    s2 = run(data_dir, tmp_path, seeds=(0,))  # same run id: failed rows are retried
    assert s2["run_id"] == s["run_id"] and s2["new"] == 4 and s2["errors"] == 0


def test_agent_run_scores_with_the_existing_scorer(data_dir, tmp_path):
    s = run(data_dir, tmp_path)
    run_dir = tmp_path / "runs" / "agent" / s["run_id"]
    df = pd.read_parquet(score_run(run_dir, data_dir))
    assert len(df) == 8
    by_q = df.groupby("question_id").correctness.first().to_dict()
    assert by_q == {
        "E901-Q1": "correct",
        "E901-Q2": "correct_abstain",
        "E902-Q1": "correct",
        "E902-Q2": "correct",
    }
    assert {"agent_status", "agent_steps", "tool_calls_json"} <= set(df.columns)
    assert set(df[df.question_id == "E901-Q1"].support) == {"supported"}


# --- tool-use metrics ------------------------------------------------------------------------


@pytest.fixture
def scored(data_dir, tmp_path):
    run_dir = tmp_path / "runs" / "agent" / run(data_dir, tmp_path)["run_id"]
    score_run(run_dir, data_dir)
    return pd.read_parquet(run_dir / "scored.parquet")


def point(df, name):
    return bootstrap_ci(df, agent_metrics.AGENT_METRICS[name], B=100).point


def test_tool_use_metrics_on_a_perfect_agent(scored):
    df = agent_metrics.add_tool_columns(scored)
    assert agent_metrics.AGENT_METRICS.keys() == {
        "right_tool_rate", "calc_result_match_rate", "valid_call_rate", "spurious_calc_rate",
    }  # fmt: skip
    for name, expected in [
        ("right_tool_rate", 1.0),
        ("calc_result_match_rate", 1.0),
        ("valid_call_rate", 1.0),
        ("spurious_calc_rate", 0.0),
    ]:
        assert bootstrap_ci(df, agent_metrics.AGENT_METRICS[name], B=200).point == expected, name


def test_tool_use_metrics_catch_wrong_spurious_and_invalid_calls(scored):
    df = scored.copy()
    calls = {
        # derived question: right tool, wrong result
        "E901-Q1": [{"name": "adjusted_strike", "arguments": {}, "result": {"result": 80.0}}],
        # non-derived questions: a calculator they didn't need, and a failed call
        "E902-Q1": [{"name": "adjusted_contracts", "arguments": {}, "result": {"result": 2}}],
        "E902-Q2": [{"name": "read_memo", "arguments": {}, "result": {"error": "unknown"}}],
    }
    df["tool_calls_json"] = df.question_id.map(lambda q: json.dumps(calls.get(q, [])))
    df = agent_metrics.add_tool_columns(df)
    assert point(df, "right_tool_rate") == 1.0
    assert point(df, "calc_result_match_rate") == 0.0
    assert bootstrap_ci(
        df, agent_metrics.AGENT_METRICS["spurious_calc_rate"], B=100
    ).point == pytest.approx(1 / 3)
    assert bootstrap_ci(
        df, agent_metrics.AGENT_METRICS["valid_call_rate"], B=100
    ).point == pytest.approx(2 / 3)


def test_wrong_tool_for_the_derived_field_is_not_counted(scored):
    df = scored.copy()
    df["tool_calls_json"] = df.question_id.map(
        lambda q: json.dumps(
            [{"name": "adjusted_contracts", "arguments": {}, "result": {"result": 75.0}}]
            if q == "E901-Q1"
            else []
        )
    )
    df = agent_metrics.add_tool_columns(df)
    assert point(df, "right_tool_rate") == 0.0


# --- report ----------------------------------------------------------------------------------


def test_report_has_tool_use_status_and_comparison_tables(scored, tmp_path):
    single_pass = scored.assign(
        correctness=["hallucinated"] * len(scored), condition="correct+4", model="qwen3-8b"
    )
    tables = build_report(scored, single_pass, B=200)
    assert set(tables) == {
        "tool_use", "status", "paired_agent_minus_single_pass", "operating_points",
    }  # fmt: skip
    op = tables["operating_points"].set_index("system")
    assert op.loc["agent", "coverage"] == 0.75  # 3 of 4 questions answered, 1 correct abstain
    assert op.loc["single_pass", "selective_risk"] == 1.0
    diff = tables["paired_agent_minus_single_pass"].set_index("metric")
    assert diff.loc["selective_risk", "diff"] == -1.0
    paths = write_report(tables, tmp_path / "out")
    assert len(paths) == 4 and all(p.exists() for p in paths)


def test_report_without_a_baseline_still_works(scored):
    tables = build_report(scored, None, B=100)
    assert set(tables) == {"tool_use", "status", "operating_points"}
    assert list(tables["operating_points"].system) == ["agent"]
