"""`ov ask` demo: BM25 -> answer -> V2 -> printed answer with citation. A scripted transport
stands in for vLLM, answering like the model would."""

import json

import pytest
from typer.testing import CliRunner

from conftest import REPO_ROOT
from optionverify import ask as ask_mod
from optionverify.cli import app
from test_inference import fake_completion, make_client

# E002-Q4: ROL 3-for-2 split, memo 36337, each adjusted contract delivers 150 shares.
QUESTION = next(
    q["text"]
    for q in map(json.loads, (REPO_ROOT / "data/questions/questions.jsonl").open())
    if q["question_id"] == "E002-Q4"
)


def scripted(content: str):
    calls = []

    async def transport(**kwargs):
        calls.append(kwargs)
        return fake_completion(content=content)

    return transport, calls


def run(tmp_path, content: str):
    transport, calls = scripted(content)
    result = ask_mod.ask(
        QUESTION, config=REPO_ROOT / "configs/e1.yaml",
        models_path=REPO_ROOT / "configs/models.yaml", data_dir=REPO_ROOT / "data",
        root=REPO_ROOT, client=make_client(tmp_path, transport),
    )  # fmt: skip
    return result, calls


def test_supported_answer_is_kept_with_its_citation(tmp_path):
    r, calls = run(tmp_path, '{"answer": 150, "source_id": "36337", "quote": "150 shares"}')
    assert "36337" in r.retrieved and len(r.retrieved) == 5
    assert r.v2.keep and r.final == 150 and r.source_id == "36337"
    user = calls[0]["messages"][1]["content"]
    assert user.count("[DOCUMENT id=") == 5 and user.endswith(f"Question: {QUESTION}")
    assert "Use only the documents" in calls[0]["messages"][0]["content"]


def test_answer_the_memo_contradicts_is_withheld(tmp_path):
    r, _ = run(tmp_path, '{"answer": 200, "source_id": "36337", "quote": null}')
    assert r.model_answer == 200 and not r.v2.keep and r.final == "UNKNOWN"


@pytest.mark.parametrize("content", ["no json here", ""])
def test_unusable_output_is_reported(tmp_path, content):
    r, _ = run(tmp_path, content)
    assert r.status == "invalid_json" and r.final is None


def test_cli_prints_the_verdict(tmp_path, monkeypatch):
    transport, _ = scripted('{"answer": 150, "source_id": "36337", "quote": "150 shares"}')
    real = ask_mod.ask
    monkeypatch.setattr(ask_mod, "ask", lambda q, **kw: real(
        q, **kw, config=REPO_ROOT / "configs/e1.yaml", data_dir=REPO_ROOT / "data",
        root=REPO_ROOT, client=make_client(tmp_path, transport)))  # fmt: skip
    res = CliRunner().invoke(app, ["ask", QUESTION, "--models",
                                   str(REPO_ROOT / "configs/models.yaml")])  # fmt: skip
    assert res.exit_code == 0, res.output
    assert "V2:        kept" in res.output and "answer:    150" in res.output
