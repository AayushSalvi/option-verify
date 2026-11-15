"""Shared test helpers and paths."""

import csv
import json
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent
FIXTURES = TESTS_DIR / "fixtures"
REPO_ROOT = TESTS_DIR.parent
CONFIGS = REPO_ROOT / "configs"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def gold_e901() -> dict:
    """A fresh, mutable copy of the 2-for-1 fixture gold record."""
    return read_json(FIXTURES / "gold" / "E901.json")
