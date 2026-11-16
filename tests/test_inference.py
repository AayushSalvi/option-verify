"""Phase 8: thinking toggle, cache keys, retries, and a full grid run against a fake server."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

from conftest import REPO_ROOT, read_jsonl
from optionverify.config import Decoding
from optionverify.inference import run as run_mod
from optionverify.inference.client import (
    DiskCache,
    InferenceError,
    Request,
    Response,
    VLLMClient,
    request_key,
)

DECODING = Decoding(temperature=0.7, top_p=0.8, top_k=20, max_tokens=1024)


def req(**kw) -> Request:
    base = dict(
        model="Qwen/Qwen3-8B",
        messages=[{"role": "user", "content": "hi"}],
        think=False,
        seed=0,
        decoding=DECODING,
    )
    return Request(**{**base, **kw})


def fake_completion(content='{"answer": 1}', reasoning=None, finish="stop"):
    msg = SimpleNamespace(content=content, reasoning_content=reasoning)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish)],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=3 if reasoning else 0),
        ),
    )


class FakeServer:
    """Stands in for vLLM: records kwargs, returns reasoning only when thinking is on."""

    def __init__(self, fail_first: int = 0, exc: Exception | None = None):
        self.calls: list[dict] = []
        self.fail_first = fail_first
        self.exc = exc

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_first:
            raise self.exc
        think = kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        return fake_completion(reasoning="let me think" if think else None)


def make_client(tmp_path: Path, server, **kw) -> VLLMClient:
    async def no_sleep(_):
        return None

    return VLLMClient(
        "http://unused", DiskCache(tmp_path / "c.jsonl"), transport=server, sleep=no_sleep, **kw
    )


# --- keys and cache --------------------------------------------------------------------------


def test_request_key_changes_with_every_input():
    base = request_key(req())
    assert request_key(req()) == base
    assert request_key(req(think=True)) != base
    assert request_key(req(seed=1)) != base
    assert request_key(req(model="Qwen/Qwen3-32B")) != base
    assert request_key(req(messages=[{"role": "user", "content": "hello"}])) != base
    assert request_key(req(decoding=DECODING.model_copy(update={"temperature": 0.6}))) != base


def test_disk_cache_roundtrip_and_torn_line(tmp_path):
    path = tmp_path / "c.jsonl"
    r = Response("x", None, "stop", 1, 2, None)
    DiskCache(path).put("k", r)
    with path.open("a") as f:
        f.write('{"key": "torn", "resp')  # a crash mid-write
    reopened = DiskCache(path)
    assert reopened.get("k") == r and len(reopened) == 1


# --- client ----------------------------------------------------------------------------------


def test_thinking_toggle_and_decoding_reach_the_server(tmp_path):
    server = FakeServer()
    client = make_client(tmp_path, server)
    off, _ = asyncio.run(client.complete(req(think=False)))
    on, _ = asyncio.run(client.complete(req(think=True)))
    assert off.reasoning_content is None and on.reasoning_content == "let me think"
    assert on.reasoning_tokens == 3
    kw = server.calls[0]
    assert kw["extra_body"] == {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}
    assert (kw["temperature"], kw["top_p"], kw["max_tokens"], kw["seed"]) == (0.7, 0.8, 1024, 0)
    assert server.calls[1]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


def test_second_identical_request_is_a_cache_hit(tmp_path):
    server = FakeServer()
    client = make_client(tmp_path, server)
    _, cached1 = asyncio.run(client.complete(req()))
    _, cached2 = asyncio.run(client.complete(req()))
    assert (cached1, cached2) == (False, True) and len(server.calls) == 1
    # A fresh client over the same file also hits.
    other = make_client(tmp_path, FakeServer())
    _, cached3 = asyncio.run(other.complete(req()))
    assert cached3 is True and other.requests_sent == 0


def test_retries_transient_errors_then_succeeds(tmp_path):
    err = openai.APIConnectionError(request=SimpleNamespace())
    server = FakeServer(fail_first=2, exc=err)
    client = make_client(tmp_path, server)
    resp, cached = asyncio.run(client.complete(req()))
    assert resp.content and not cached and len(server.calls) == 3


def test_persistent_failure_raises_and_is_not_cached(tmp_path):
    err = openai.APIConnectionError(request=SimpleNamespace())
    server = FakeServer(fail_first=99, exc=err)
    client = make_client(tmp_path, server, max_retries=2)
    with pytest.raises(InferenceError):
        asyncio.run(client.complete(req()))
    assert len(server.calls) == 3 and len(client.cache) == 0


def test_non_retryable_error_fails_immediately(tmp_path):
    resp = SimpleNamespace(status_code=400, headers={}, request=SimpleNamespace())
    err = openai.BadRequestError("bad", response=resp, body=None)
    server = FakeServer(fail_first=99, exc=err)
    client = make_client(tmp_path, server)
    with pytest.raises(InferenceError):
        asyncio.run(client.complete(req()))
    assert len(server.calls) == 1


# --- grid run --------------------------------------------------------------------------------


@pytest.fixture
def e1_small(tmp_path):
    """configs/e1.yaml shrunk to one model, 2 seeds, so the grid is easy to count."""
    cfg = (REPO_ROOT / "configs" / "e1.yaml").read_text(encoding="utf-8")
    cfg = cfg.replace("models: [qwen3-8b, qwen3-32b]", "models: [qwen3-8b]")
    cfg = cfg.replace("seeds: [0, 1, 2]", "seeds: [0, 1]")
    path = tmp_path / "e1.yaml"
    path.write_text(cfg, encoding="utf-8")
    return path


def run(e1_small, tmp_path, server, limit=3, split="dev"):
    client = make_client(tmp_path, server)
    return run_mod.run_experiment(
        e1_small,
        split,
        models_path=REPO_ROOT / "configs" / "models.yaml",
        data_dir=REPO_ROOT / "data",
        runs_dir=tmp_path / "runs",
        root=REPO_ROOT,
        limit=limit,
        clients={"qwen3-8b": client},
    )


def test_grid_size_and_outputs(e1_small, tmp_path):
    server = FakeServer()
    summary = run(e1_small, tmp_path, server)
    # 3 questions x 3 evidence levels x 1 model x 2 thinking x 2 seeds
    assert summary["total"] == 36 and summary["new"] == 36 and summary["errors"] == 0
    out = Path(summary["path"])
    rows = read_jsonl(out / "raw.jsonl")
    assert len(rows) == 36 and {"config.yaml", "meta.json", "raw.jsonl"} <= {
        p.name for p in out.iterdir()
    }
    assert {r["condition"] for r in rows} == {"none", "correct", "correct+4"}
    assert all(r["content"] and not r["error"] and not r["cached"] for r in rows)
    think_rows = [r for r in rows if r["think"]]
    assert all(r["reasoning_content"] for r in think_rows)
    assert all(r["reasoning_content"] is None for r in rows if not r["think"])


def test_rerun_makes_zero_new_requests(e1_small, tmp_path):
    first = FakeServer()
    s1 = run(e1_small, tmp_path, first)
    second = FakeServer()
    s2 = run(e1_small, tmp_path, second)
    assert s1["run_id"] == s2["run_id"]
    assert second.calls == []
    assert s2["cached"] == s2["total"] and s2["new"] == 0


def test_only_the_requested_split_is_run(e1_small, tmp_path):
    splits = json.loads((REPO_ROOT / "data" / "splits.json").read_text())
    summary = run(e1_small, tmp_path, FakeServer(), limit=None, split="test")
    rows = read_jsonl(Path(summary["path"]) / "raw.jsonl")
    assert {splits[r["event_id"]] for r in rows} == {"test"}


def test_prompts_have_the_right_system_prompt_and_documents(e1_small, tmp_path):
    server = FakeServer()
    run(e1_small, tmp_path, server, limit=1)
    by_docs = {}
    for call in server.calls:
        user = call["messages"][1]["content"]
        by_docs.setdefault(user.count("[DOCUMENT id="), call["messages"][0]["content"])
    assert set(by_docs) == {0, 1, 5}
    assert "your own knowledge" in by_docs[0] and "Use only the documents" in by_docs[1]


def test_failures_are_kept_with_an_error_label(e1_small, tmp_path):
    err = openai.APIConnectionError(request=SimpleNamespace())
    server = FakeServer(fail_first=10_000, exc=err)
    client = make_client(tmp_path, server, max_retries=0)
    summary = run_mod.run_experiment(
        e1_small, "dev",
        models_path=REPO_ROOT / "configs" / "models.yaml",
        data_dir=REPO_ROOT / "data", runs_dir=tmp_path / "runs", root=REPO_ROOT,
        limit=1, clients={"qwen3-8b": client},
    )  # fmt: skip
    rows = read_jsonl(Path(summary["path"]) / "raw.jsonl")
    assert summary["errors"] == summary["total"] == len(rows)
    assert all(r["error"] for r in rows)
