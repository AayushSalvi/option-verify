"""Rehearsal of the whole pipeline on the real data, over real HTTP, with a fake vLLM server.

Every `ov` command a GPU run needs is exercised in order, so the only thing left for the real
run is pointing configs/models.yaml at a real server. This is a plumbing test: the stand-in
model says nothing about how a real model will score.
"""

import json
import os
import shutil

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from conftest import REPO_ROOT, read_jsonl
from fake_vllm import FakeVLLM
from optionverify.cli import app
from optionverify.schemas import CorrectnessLabel, SupportLabel

pytest.importorskip("langgraph")  # the agent commands need `uv sync --extra agent`

runner = CliRunner()


def ov(*args: str, ok: bool = True):
    result = runner.invoke(app, list(args), terminal_width=200)
    if ok:
        assert result.exit_code == 0, f"ov {' '.join(args)}\n{result.output}"
    return result


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A scratch working directory that looks like the repo, wired to a fake server."""
    work = tmp_path_factory.mktemp("world")
    for name in ("data", "prompts", "scripts"):
        os.symlink(REPO_ROOT / name, work / name)
    (work / "configs").mkdir()
    server = FakeVLLM(REPO_ROOT / "data")
    url = server.start()

    models = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    models["qwen3-8b"]["base_url"] = url
    (work / "configs" / "models.yaml").write_text(yaml.safe_dump(models))
    e1 = yaml.safe_load((REPO_ROOT / "configs" / "e1.yaml").read_text(encoding="utf-8"))
    e1.update(models=["qwen3-8b"], seeds=[0])
    (work / "configs" / "e1.yaml").write_text(yaml.safe_dump(e1))
    for name in ("e2", "e3", "e4"):
        shutil.copy(REPO_ROOT / "configs" / f"{name}.yaml", work / "configs" / f"{name}.yaml")

    cwd = os.getcwd()
    os.chdir(work)
    yield work, server
    os.chdir(cwd)
    server.stop()


@pytest.fixture(scope="module")
def e1_run(world):
    work, server = world
    result = ov("run", "--config", "configs/e1.yaml", "--split", "dev")
    run_dir = next((work / "runs" / "e1").iterdir())
    return run_dir, result.output, server.requests


# --- data stages reproduce what is committed ---------------------------------------------------


def test_preflight_passes_against_the_fake_server(world):
    import importlib.util

    spec = importlib.util.spec_from_file_location("preflight", REPO_ROOT / "scripts/preflight.py")
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    assert preflight.main(["--root", str(world[0])]) == 0


def test_preflight_catches_a_wrong_model_name_and_a_placeholder(world, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("preflight", REPO_ROOT / "scripts/preflight.py")
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    work, _ = world
    broken = tmp_path / "root"
    shutil.copytree(work / "configs", broken / "configs")
    for name in ("data", "prompts"):
        os.symlink(REPO_ROOT / name, broken / name)
    models = yaml.safe_load((broken / "configs" / "models.yaml").read_text(encoding="utf-8"))
    models["qwen3-8b"]["name"] = "Qwen/Some-Other-Model"
    (broken / "configs" / "models.yaml").write_text(yaml.safe_dump(models))
    assert preflight.main(["--root", str(broken)]) == 1
    models["qwen3-8b"]["base_url"] = "http://GPU_HOST:8000/v1"
    (broken / "configs" / "models.yaml").write_text(yaml.safe_dump(models))
    assert preflight.main(["--root", str(broken)]) == 1


def test_check_events_reproduces_the_frozen_split(world):
    work, _ = world
    ov("check-events", "--splits", str(work / "splits_again.json"))
    assert (work / "splits_again.json").read_text(encoding="utf-8") == (
        REPO_ROOT / "data/splits.json"
    ).read_text(encoding="utf-8")


def test_validate_gold_passes_on_all_events(world):
    ov("validate-gold")


def test_questions_and_contexts_rebuild_identically(world):
    work, _ = world
    ov("make-questions", "--out-dir", str(work / "q"))
    for name in ("questions.jsonl", "answers.jsonl"):
        assert (work / "q" / name).read_text(encoding="utf-8") == (
            REPO_ROOT / "data/questions" / name
        ).read_text(encoding="utf-8")
    ov("build-contexts", "--exp", "e1", "--questions", str(work / "q/questions.jsonl"),
       "--out-dir", str(work / "ctx"))  # fmt: skip
    for name in ("e1.jsonl", "e1_meta.jsonl"):
        assert (work / "ctx" / name).read_text(encoding="utf-8") == (
            REPO_ROOT / "data/contexts" / name
        ).read_text(encoding="utf-8")


# --- E1: run, rerun, score ---------------------------------------------------------------------


def test_e1_run_covers_the_whole_dev_grid_without_errors(world, e1_run):
    work, _ = world
    run_dir, output, _ = e1_run
    splits = json.loads((REPO_ROOT / "data/splits.json").read_text(encoding="utf-8"))
    n_dev_q = sum(
        splits[q["event_id"]] == "dev"
        for q in read_jsonl(REPO_ROOT / "data/questions/questions.jsonl")
    )
    rows = read_jsonl(run_dir / "raw.jsonl")
    assert len(rows) == n_dev_q * 3 * 2 * 1  # evidence x thinking x seeds
    assert all(r["error"] is None for r in rows)
    assert {r["condition"] for r in rows} == {"none", "correct", "correct+4"}
    thinking = [r for r in rows if r["think"]]
    assert thinking and all(r["reasoning_content"] for r in thinking)
    assert all(r["reasoning_content"] is None for r in rows if not r["think"])
    assert "0 errors" in output
    assert (run_dir / "config.yaml").exists() and (run_dir / "meta.json").exists()


def test_rerunning_the_same_config_sends_zero_new_requests(world, e1_run):
    _, server = world
    _, _, requests_after_first = e1_run
    result = ov("run", "--config", "configs/e1.yaml", "--split", "dev")
    assert server.requests == requests_after_first
    assert "0 new" in result.output


def test_score_labels_every_row_and_keeps_failures(world, e1_run):
    run_dir, _, _ = e1_run
    ov("score", "--run", str(run_dir))
    scored = pd.read_parquet(run_dir / "scored.parquet")
    assert len(scored) == len(read_jsonl(run_dir / "raw.jsonl"))
    assert set(scored.correctness) <= {c.value for c in CorrectnessLabel}
    assert set(scored.support) <= {s.value for s in SupportLabel}
    # The fake server emits junk and max_tokens cutoffs: they must be labeled, never dropped.
    assert {"invalid_json", "truncated"} <= set(scored.correctness)
    assert {"correct", "hallucinated", "correct_abstain", "over_abstain"} <= set(scored.correctness)
    closed_book = scored[scored.condition == "none"]
    assert (closed_book.support == "n/a").all()  # no documents, nothing to support


# --- E3 ----------------------------------------------------------------------------------------


def test_e3_verify_then_report(world, e1_run):
    work, _ = world
    run_dir, _, _ = e1_run
    ov("score", "--run", str(run_dir))
    ov("verify", "--run", str(run_dir))
    verdicts = pd.read_parquet(run_dir / "verdicts.parquet")
    assert set(verdicts.verifier) == {"v0", "v1", "v2"}
    assert set(verdicts.condition) == {"correct", "correct+4"}  # E3 never verifies closed-book
    assert verdicts[verdicts.verifier == "v0"].keep.all()
    out = work / "tables"
    ov("e3-report", "--run", str(run_dir), "--out-dir", str(out))
    summary = pd.read_csv(out / "e3_summary.csv")
    assert {"errors_removed_rate", "false_rejection_rate", "coverage"} <= set(summary.metric)
    op = pd.read_csv(out / "e3_operating.csv").set_index("verifier")
    assert op.loc["v0", "coverage"] >= op.loc["v1", "coverage"] >= 0  # withholding only lowers it
    assert op.loc["v0", "coverage"] >= op.loc["v2", "coverage"]
    paired = pd.read_csv(out / "e3_paired_vs_v0.csv")
    assert (paired[paired.metric == "coverage"]["diff"] <= 1e-9).all()


# --- agent -------------------------------------------------------------------------------------


def test_agent_run_score_and_report(world, e1_run):
    work, server = world
    e1_dir, _, _ = e1_run
    ov("score", "--run", str(e1_dir))
    result = ov("run-agent", "--split", "dev", "--limit", "25", "--concurrency", "2")
    agent_dir = next((work / "runs" / "agent").iterdir())
    rows = read_jsonl(agent_dir / "raw.jsonl")
    assert len(rows) == 25 and all(r["error"] is None for r in rows)
    assert any(r["tool_calls"] for r in rows), "the fake model should call the calculator"
    assert "statuses" not in result.output or "run-agent" in result.output
    ov("score", "--run", str(agent_dir))
    scored = pd.read_parquet(agent_dir / "scored.parquet")
    assert len(scored) == 25 and "agent_status" in scored.columns
    out = work / "agent_tables"
    ov("agent-report", "--agent", str(agent_dir), "--baseline", str(e1_dir),
       "--baseline-condition", "correct+4", "--out-dir", str(out))  # fmt: skip
    tool_use = pd.read_csv(out / "agent_tool_use.csv").set_index("metric")
    assert tool_use.loc["valid_call_rate", "point"] == 1.0  # the fake always sends valid args
    assert (out / "agent_operating_points.csv").exists()
    assert (out / "agent_paired_agent_minus_single_pass.csv").exists()


# --- every command is wired --------------------------------------------------------------------


def test_every_command_shows_help(world):
    commands = [c.name or c.callback.__name__.replace("_", "-") for c in app.registered_commands]
    assert len(commands) >= 16
    for name in commands:
        ov(name, "--help")
