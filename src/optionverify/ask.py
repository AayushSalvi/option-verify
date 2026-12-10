"""`ov ask "question"`: the pipeline end to end on one free-text question (optional demo).

BM25 top-5 over every memo -> the frozen E1 answer prompt -> the model -> V2 typed check ->
the answer with its citation, or UNKNOWN if V2 withholds it. A demo, not an experiment: it
touches no labels and writes nothing but the shared response cache.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from optionverify.config import load_experiment_config, load_models_config
from optionverify.contexts.bm25 import TOP_K, MemoIndex
from optionverify.contexts.build import load_corpus
from optionverify.inference.client import DiskCache, Request, VLLMClient
from optionverify.inference.run import _render
from optionverify.parsing.parse_output import parse_output
from optionverify.schemas import UNKNOWN, ContextItem, Value
from optionverify.verify.quote_check import VerifierDecision
from optionverify.verify.typed_verifier import typed_check


@dataclass(frozen=True)
class AskResult:
    retrieved: list[str]
    status: str  # parse status: ok / invalid_json / truncated
    model_answer: Value | None
    source_id: str | None
    quote: str | None
    v2: VerifierDecision | None
    final: Value | None  # model_answer if V2 keeps it, else UNKNOWN
    reasoning: str | None


def ask(
    question: str,
    *,
    model_key: str = "qwen3-8b",
    think: bool = False,
    seed: int = 0,
    config: Path = Path("configs/e1.yaml"),
    models_path: Path = Path("configs/models.yaml"),
    data_dir: Path = Path("data"),
    runs_dir: Path = Path("runs"),
    root: Path = Path("."),
    client: VLLMClient | None = None,
) -> AskResult:
    cfg = load_experiment_config(config)
    models = load_models_config(models_path)
    texts = load_corpus(data_dir).texts
    ids = MemoIndex(texts).retrieve(question, TOP_K)
    docs = [ContextItem(source_id=i, text=texts[i]) for i in ids]
    req = Request(
        model=models.models[model_key].name,
        messages=_render(cfg.prompt_system, cfg.prompt_user, docs, question, root),
        think=think, seed=seed, decoding=models.decoding_for(think),
    )  # fmt: skip
    if client is None:
        cache = DiskCache(runs_dir / "cache" / "responses.jsonl")
        client = VLLMClient(models.models[model_key].base_url, cache)
    response, _ = asyncio.run(client.complete(req))
    parsed = parse_output(response.content, response.finish_reason, None)
    if parsed.status != "ok":
        return AskResult(ids, parsed.status, None, None, None, None, None,
                         response.reasoning_content)  # fmt: skip
    decision = typed_check(parsed.answer, parsed.source_id, docs, question=question)
    final = parsed.answer if decision.keep else UNKNOWN
    return AskResult(ids, "ok", parsed.answer, parsed.source_id, parsed.quote, decision, final,
                     response.reasoning_content)  # fmt: skip
