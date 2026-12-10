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


# Subpackages that need an optional extra, and the module that extra installs.
OPTIONAL_EXTRAS = {
    "optionverify.agent": "langgraph",  # uv sync --extra agent
    "optionverify.mcpserver": "mcp",  # uv sync --extra mcp
}


def test_every_module_imports():
    for mod in pkgutil.walk_packages(optionverify.__path__, prefix="optionverify."):
        needs = [
            dep
            for pkg, dep in OPTIONAL_EXTRAS.items()
            if mod.name == pkg or mod.name.startswith(pkg + ".")
        ]
        if any(importlib.util.find_spec(dep) is None for dep in needs):
            continue
        importlib.import_module(mod.name)


def test_ov_help_lists_all_commands():
    result = CliRunner().invoke(app, ["--help"], terminal_width=200)
    assert result.exit_code == 0, result.output
    for cmd in COMMANDS:
        assert cmd in result.output
