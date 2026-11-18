"""The test split is guarded: it needs the freeze-v1 tag, and nothing that determines results may
have changed since. Exercised against throwaway git repositories."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from optionverify.cli import app
from optionverify.freeze import FREEZE_TAG, FreezeError, check_freeze

MODELS = {
    "qwen3-8b": {"name": "Qwen/Qwen3-8B", "base_url": "http://GPU_HOST:8000/v1"},
    "decoding": {"think_off": {"temperature": 0.7}, "think_on": {"temperature": 0.6}},
}


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
        check=True, capture_output=True,
    )  # fmt: skip


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("OV_ALLOW_UNFROZEN", raising=False)
    files = {
        "prompts/answer_system.txt": "system",
        "configs/e1.yaml": "experiment: e1",
        "configs/models.yaml": yaml.safe_dump(MODELS),
        "src/optionverify/scoring/score.py": "x = 1",
        "src/optionverify/analysis/plots.py": "y = 1",
        "data/splits.json": "{}",
    }
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "work")
    return tmp_path


def freeze(repo: Path) -> None:
    git(repo, "tag", FREEZE_TAG)


def test_dev_is_never_guarded(repo):
    assert check_freeze("dev", repo=repo) is None


def test_test_split_needs_the_tag(repo):
    with pytest.raises(FreezeError, match="freeze-v1"):
        check_freeze("test", repo=repo)


def test_frozen_and_unchanged_passes(repo):
    freeze(repo)
    assert check_freeze("test", repo=repo) is None


@pytest.mark.parametrize(
    "rel",
    ["prompts/answer_system.txt", "src/optionverify/scoring/score.py", "configs/e1.yaml"],
)
def test_editing_a_frozen_file_blocks_the_test_split(repo, rel):
    freeze(repo)
    (repo / rel).write_text("changed")
    with pytest.raises(FreezeError, match=rel):
        check_freeze("test", repo=repo)
    git(repo, "commit", "-aqm", "tuned after freeze")  # committing it does not make it frozen
    with pytest.raises(FreezeError, match=rel):
        check_freeze("test", repo=repo)


def test_a_new_untracked_file_in_a_frozen_folder_blocks_it(repo):
    freeze(repo)
    (repo / "prompts" / "new_prompt.txt").write_text("sneaky")
    with pytest.raises(FreezeError, match="new_prompt"):
        check_freeze("test", repo=repo)


def test_unfrozen_code_may_change_freely(repo):
    freeze(repo)
    (repo / "src/optionverify/analysis/plots.py").write_text("y = 2")
    assert check_freeze("test", repo=repo) is None


def test_moving_the_server_is_allowed_but_changing_the_model_or_decoding_is_not(repo):
    freeze(repo)
    moved = yaml.safe_load((repo / "configs/models.yaml").read_text())
    moved["qwen3-8b"]["base_url"] = "http://10.0.0.5:8000/v1"
    (repo / "configs/models.yaml").write_text(yaml.safe_dump(moved))
    assert check_freeze("test", repo=repo) is None

    moved["decoding"]["think_on"]["temperature"] = 0.9
    (repo / "configs/models.yaml").write_text(yaml.safe_dump(moved))
    with pytest.raises(FreezeError, match="decoding"):
        check_freeze("test", repo=repo)

    moved["decoding"]["think_on"]["temperature"] = 0.6
    moved["qwen3-8b"]["name"] = "Qwen/Qwen3-8B-AWQ"
    (repo / "configs/models.yaml").write_text(yaml.safe_dump(moved))
    with pytest.raises(FreezeError, match="model names"):
        check_freeze("test", repo=repo)


def test_escape_hatches_warn_instead_of_passing_silently(repo, monkeypatch):
    assert "WARNING" in check_freeze("test", allow_unfrozen=True, repo=repo)
    monkeypatch.setenv("OV_ALLOW_UNFROZEN", "1")
    assert "WARNING" in check_freeze("test", repo=repo)


def test_outside_a_git_checkout_the_freeze_cannot_be_verified(tmp_path):
    with pytest.raises(FreezeError, match="git checkout"):
        check_freeze("test", repo=tmp_path)


# --- wired into the commands --------------------------------------------------------------------


def test_run_and_run_agent_refuse_the_test_split_without_a_freeze(tmp_path, monkeypatch):
    monkeypatch.delenv("OV_ALLOW_UNFROZEN", raising=False)
    monkeypatch.chdir(tmp_path)  # a directory with no git repo: nothing can be verified
    runner = CliRunner()
    for cmd in (["run", "--config", "configs/e1.yaml"], ["run-agent"]):
        result = runner.invoke(app, [*cmd, "--split", "test"])
        assert result.exit_code == 2, result.output
        assert "refusing to run split=test" in result.output


def test_dev_split_is_not_blocked_by_the_guard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["run", "--config", "configs/missing.yaml", "--split", "dev"])
    assert "refusing" not in result.output  # fails later, on the missing config, not on the guard
    assert os.getcwd() == str(tmp_path)
