"""Phase 0 smoke tests: the package imports and the `ov` CLI lists every command."""

import importlib
import importlib.util
import pkgutil

from typer.testing import CliRunner

import optionverify
from optionverify.cli import app

COMMANDS = [
    "check-events",
    "ingest",
    "gold-template",
    "validate-gold",
    "gold-agreement",
    "gold-merge",
    "make-questions",
    "build-contexts",
    "run",
    "score",
    "verify",
    "analyze",
]


def test_every_module_imports():
    has_langgraph = importlib.util.find_spec("langgraph") is not None
    for mod in pkgutil.walk_packages(optionverify.__path__, prefix="optionverify."):
        if mod.name.startswith("optionverify.agent") and not has_langgraph:
            continue  # optional extra: uv sync --extra agent
        importlib.import_module(mod.name)


def test_ov_help_lists_all_commands():
    result = CliRunner().invoke(app, ["--help"], terminal_width=200)
    assert result.exit_code == 0, result.output
    for cmd in COMMANDS:
        assert cmd in result.output
