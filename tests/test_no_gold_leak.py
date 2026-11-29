"""Phase 9: nothing the model or verifier runs through can reach the answer key.

Statically checks that inference/, contexts/, verify/, agent/, v3/ and mcpserver/ never import
`scoring` and never mention the label or answer-key paths.
"""

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "optionverify"
PACKAGES = ["inference", "contexts", "verify", "agent", "v3", "mcpserver"]
FORBIDDEN_TEXT = re.compile(r"data/gold|gold/|answers\.jsonl|answers_path", re.IGNORECASE)


def python_files(pkg: str):
    return sorted((SRC / pkg).rglob("*.py"))


@pytest.mark.parametrize("pkg", PACKAGES)
def test_no_scoring_import(pkg):
    for path in python_files(pkg):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                names = [base] + [f"{base}.{a.name}" for a in node.names]
            for name in names:
                parts = name.split(".")
                assert "scoring" not in parts, f"{path.name} imports {name}"
                assert "gold" not in parts, f"{path.name} imports {name}"


@pytest.mark.parametrize("pkg", PACKAGES)
def test_no_reference_to_gold_or_answer_key_paths(pkg):
    for path in python_files(pkg):
        hit = FORBIDDEN_TEXT.search(path.read_text(encoding="utf-8"))
        assert hit is None, f"{path.name} mentions {hit.group(0)!r}"


def test_the_checker_catches_a_violation(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text('from optionverify.scoring import score\nPATH = "data/gold/E001.json"\n')
    tree = ast.parse(bad.read_text())
    assert any(
        isinstance(n, ast.ImportFrom) and "scoring" in (n.module or "") for n in ast.walk(tree)
    )
    assert FORBIDDEN_TEXT.search(bad.read_text())
