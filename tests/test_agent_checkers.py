"""Agent checker choice, after-the-fact V0/V1/V2 on a v0 run, and the report built on them."""

import pandas as pd
import pytest

pytest.importorskip("langgraph")

from conftest import FIXTURES, read_jsonl  # noqa: E402
from optionverify.agent.eval import run_id_for  # noqa: E402
from optionverify.agent.verify import verify_agent_run  # noqa: E402
from optionverify.analysis.agent_report import build_report, failure_cases  # noqa: E402
from optionverify.scoring.score import score_run  # noqa: E402
from test_agent_eval import PROMPT, data_dir, run  # noqa: E402, F401  (fixture)


def test_v1_run_ids_are_unchanged_and_other_checkers_get_their_own():
    args = ("m", False, [0], "dev", None, PROMPT)
    assert run_id_for(*args) == run_id_for(*args, "v1")
    assert len({run_id_for(*args, v) for v in ("v0", "v1", "v2")}) == 3


def test_unknown_checker_is_refused(data_dir, tmp_path):  # noqa: F811
    with pytest.raises(ValueError, match="unknown verifier"):
        run(data_dir, tmp_path, verifier="v9")


@pytest.mark.parametrize("checker", ["v0", "v2"])
def test_graph_runs_with_each_checker(data_dir, tmp_path, checker):  # noqa: F811
    s = run(data_dir, tmp_path, seeds=(0,), verifier=checker)
    rows = read_jsonl(tmp_path / "runs" / "agent" / s["run_id"] / "raw.jsonl")
    assert s["errors"] == 0 and {r["agent_verifier"] for r in rows} == {checker}
    assert all(r["draft"] for r in rows)
    if checker == "v0":
        assert "withheld" not in s["statuses"]


@pytest.fixture
def v0_run(data_dir, tmp_path):  # noqa: F811
    s = run(data_dir, tmp_path, seeds=(0, 1), verifier="v0")
    run_dir = tmp_path / "runs" / "agent" / s["run_id"]
    verify_agent_run(run_dir, data_dir)
    score_run(run_dir, data_dir)
    return run_dir


def test_after_the_fact_verdicts_cover_every_row_and_checker(v0_run):
    v = pd.read_parquet(v0_run / "verdicts.parquet")
    assert len(v) == 8 * 3 and set(v.verifier) == {"v0", "v1", "v2"}
    assert v[v.verifier == "v0"]["keep"].all()
    abstained = v[v.question_id == "E901-Q2"]  # the stand-in answers UNKNOWN there
    assert abstained["keep"].all() and set(abstained.reason) == {"nothing asserted"}


def test_after_the_fact_checks_need_an_unfiltered_run(data_dir, tmp_path):  # noqa: F811
    s = run(data_dir, tmp_path, seeds=(0,))  # default: V1 inside the graph
    with pytest.raises(ValueError, match="only to a `--verifier v0` run"):
        verify_agent_run(tmp_path / "runs" / "agent" / s["run_id"], data_dir)


def test_report_compares_each_checker_to_single_pass(v0_run, tmp_path):
    scored = pd.read_parquet(v0_run / "scored.parquet")
    verdicts = pd.read_parquet(v0_run / "verdicts.parquet")
    baseline = scored.assign(condition="bm25", seed=scored.seed)  # same answers: no difference
    extra = baseline.assign(seed=7)  # seeds the agent did not run are dropped
    t = build_report(scored, pd.concat([baseline, extra]), verdicts=verdicts, B=200)
    op = t["operating_points"].set_index("system")
    assert set(op.index) == {"agent+v0", "agent+v1", "agent+v2", "single_pass"}
    assert op.loc["single_pass", "n_rows"] == len(scored)
    p = t["paired_vs_single_pass"]
    v0 = p[(p.system == "agent+v0") & (p.metric == "coverage")].iloc[0]
    assert v0["diff"] == 0 and v0["matched_coverage"] and v0["verdict"] == "no clear difference"
    assert {"tool_use", "status", "checker_effect"} <= set(t)
    cases = failure_cases(scored, verdicts, v0_run / "raw.jsonl",
                          FIXTURES / "questions.jsonl", tmp_path / "agent.md")  # fmt: skip
    assert cases.read_text().startswith("# Agent failure cases")


def test_cli_agent_verify_and_report(v0_run, data_dir, tmp_path):  # noqa: F811
    from typer.testing import CliRunner

    from optionverify.cli import app

    (v0_run / "verdicts.parquet").unlink()
    res = CliRunner().invoke(app, ["agent-verify", "--run", str(v0_run), "--data-dir",
                                   str(data_dir)])  # fmt: skip
    assert res.exit_code == 0, res.output
    base = tmp_path / "base"
    base.mkdir()
    pd.read_parquet(v0_run / "scored.parquet").assign(condition="bm25").to_parquet(
        base / "scored.parquet")  # fmt: skip
    out = tmp_path / "results"
    res = CliRunner().invoke(app, [
        "agent-report", "--agent", str(v0_run), "--baseline", str(base),
        "--baseline-condition", "bm25", "--no-baseline-think",
        "--out-dir", str(out / "tables"), "--failures-dir", str(out / "failures"),
        "--questions", str(FIXTURES / "questions.jsonl"),
    ])  # fmt: skip
    assert res.exit_code == 0, res.output
    assert (out / "tables" / "agent_paired_vs_single_pass.csv").exists()
    assert (out / "failures" / "agent.md").exists()
