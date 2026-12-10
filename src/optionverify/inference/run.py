"""Expand a config into a request grid and run it.

Phase 8. Command: `ov run --config configs/e1.yaml --split dev`.

E1 grid = questions x evidence conditions x models x thinking x seeds.
E2 grid (memo vs. memory), per counterfactual question: the authentic memo, the altered memo
(its magnitude, `small` or `large`), each x models x thinking x seeds; plus the closed-book
`probe` condition (no memo, probe seeds, probe thinking) that marks stable priors. Both memos
are shown under the same source_id and the same prompt, so nothing tells the model which kind
it got (CLAUDE.md rule 2).
Each cell goes through the disk cache (runs/cache/responses.jsonl), so re-running a config
sends zero new requests. Writes runs/{exp}/{run_id}/raw.jsonl (one row per grid cell, failures
included with an `error`) plus config.yaml and meta.json.
The E1 `bm25` evidence level (end-to-end add-on) retrieves the top-5 memos per question with BM25
over every memo, authentic and distractor, using only the question text; those rows carry
`context_source_ids` like E4's, because the frozen data/contexts/e1.jsonl has no bm25 entries.
E4 grid (prompt wording) = questions x prompts x models x thinking x seeds, each with the same
documents as the E1 evidence level in the config (the frozen data/contexts/e1.jsonl). Only the
system prompt differs between prompts. The row's `condition` is the prompt name, and the rows
carry `context_source_ids` so `ov score` can rebuild the documents without an e4 contexts file.
FaithEval grid (optional extra) = data/faitheval/items.jsonl x models x thinking x seeds, each item
with its own context as the one document and the E1 prompts. The split is not used (FaithEval
items are not ours); `event_id` is the item id, so each item is its own bootstrap cluster.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jinja2

from optionverify.config import (
    E1Config,
    E2Config,
    E4Config,
    FaithEvalConfig,
    ModelsConfig,
    check_model_keys,
    config_hash,
    load_experiment_config,
    load_models_config,
)
from optionverify.contexts.bm25 import TOP_K, MemoIndex
from optionverify.contexts.build import load_corpus
from optionverify.inference.client import (
    DiskCache,
    InferenceError,
    Request,
    VLLMClient,
    request_key,
)
from optionverify.schemas import ContextItem, EvidenceLevel, Question

# Template rendering must fail loudly on a missing variable.
_JINJA = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=False)


@dataclass(frozen=True)
class ExternalQuestion:
    """A question that is not one of ours (FaithEval): just the fields a grid row needs."""

    question_id: str
    event_id: str
    text: str


@dataclass(frozen=True)
class GridItem:
    question: Question | ExternalQuestion
    condition: str  # EvidenceLevel value (E1), authentic/small/large/probe (E2), prompt (E4)
    model_key: str
    think: bool
    seed: int
    request: Request
    context_source_ids: tuple[str, ...] | None = None  # E4: lets the scorer rebuild the documents


# --------------------------------------------------------------------------- inputs


def read_contexts(path: Path) -> dict[tuple[str, str], list[ContextItem]]:
    """(question_id, condition) -> ordered documents, from data/contexts/{exp}.jsonl."""
    out: dict[tuple[str, str], list[ContextItem]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            out[(row["question_id"], row["condition"])] = [
                ContextItem.model_validate(i) for i in row["items"]
            ]
    return out


def read_questions(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        return [Question.model_validate_json(line) for line in f if line.strip()]


def _render(
    system_file: str, user_file: str, items: list[ContextItem], question: str, root: Path
) -> list[dict[str, str]]:
    system = (root / system_file).read_text(encoding="utf-8").strip()
    user = _JINJA.from_string((root / user_file).read_text(encoding="utf-8")).render(
        documents=items, question=question
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render_messages(
    cfg: E1Config, condition: EvidenceLevel, items: list[ContextItem], question: str, root: Path
) -> list[dict[str, str]]:
    system_file = cfg.closed_book_system if condition == EvidenceLevel.NONE else cfg.prompt_system
    return _render(system_file, cfg.prompt_user, items, question, root)


def bm25_contexts(
    questions: list[Question], data_dir: Path, k: int = TOP_K
) -> dict[tuple[str, str], list[ContextItem]]:
    """(question_id, 'bm25') -> the top-k memos for the question text, best first."""
    texts = load_corpus(data_dir).texts
    index = MemoIndex(texts)
    return {
        (q.question_id, EvidenceLevel.BM25.value): [
            ContextItem(source_id=i, text=texts[i]) for i in index.retrieve(q.text, k)
        ]
        for q in questions
    }


# --------------------------------------------------------------------------- grid


def build_grid(
    cfg: E1Config,
    models: ModelsConfig,
    questions: list[Question],
    contexts: dict[tuple[str, str], list[ContextItem]],
    splits: dict[str, str],
    split: str,
    root: Path,
    limit: int | None = None,
) -> list[GridItem]:
    chosen = sorted(
        (q for q in questions if splits[q.event_id] == split), key=lambda q: q.question_id
    )
    if limit is not None:
        chosen = chosen[:limit]
    grid: list[GridItem] = []
    for q in chosen:
        for condition in cfg.evidence:
            items = contexts[(q.question_id, condition.value)]
            messages = render_messages(cfg, condition, items, q.text, root)
            ids = tuple(i.source_id for i in items) if condition == EvidenceLevel.BM25 else None
            for model_key in cfg.models:
                for think in cfg.thinking:
                    for seed in cfg.seeds:
                        req = Request(
                            model=models.models[model_key].name,
                            messages=messages,
                            think=think,
                            seed=seed,
                            decoding=models.decoding_for(think),
                        )
                        grid.append(GridItem(q, condition.value, model_key, think, seed, req, ids))
    return grid


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def variant_of(question_id: str) -> str:
    """'E003-ratio-small-Q1' -> 'E003-ratio-small'."""
    return question_id.rsplit("-Q", 1)[0]


def build_e2_grid(
    cfg: E2Config,
    models: ModelsConfig,
    data_dir: Path,
    splits: dict[str, str],
    split: str,
    root: Path,
    limit: int | None = None,
) -> list[GridItem]:
    """Per counterfactual question: authentic and altered memo trials, plus the probe."""
    cf = data_dir / "counterfactual"
    index = {r["variant_id"]: r for r in _read_jsonl(cf / "index.jsonl")}
    questions = sorted(
        (
            q
            for q in read_questions(cf / "questions.jsonl")
            if splits[q.event_id] == split
            and index[variant_of(q.question_id)]["field"] in cfg.perturb_fields
        ),
        key=lambda q: q.question_id,
    )
    if limit is not None:
        questions = questions[:limit]

    def items(q: Question, kind: str, memo_id: str) -> list[ContextItem]:
        if kind == "authentic":
            path = data_dir / "text" / f"{memo_id}.txt"
        else:
            path = cf / q.event_id / f"{variant_of(q.question_id)}.txt"
        return [ContextItem(source_id=memo_id, text=path.read_text(encoding="utf-8"))]

    grid: list[GridItem] = []
    for q in questions:
        meta = index[variant_of(q.question_id)]
        kinds = [k for k in ("authentic", meta["magnitude"]) if k in cfg.conditions]
        for kind in kinds:
            msgs = _render(
                cfg.prompt_system, cfg.prompt_user, items(q, kind, meta["source_memo_id"]),
                q.text, root,
            )  # fmt: skip
            for model_key in cfg.models:
                for think in cfg.thinking:
                    for seed in cfg.seeds:
                        req = Request(
                            model=models.models[model_key].name, messages=msgs, think=think,
                            seed=seed, decoding=models.decoding_for(think),
                        )  # fmt: skip
                        grid.append(GridItem(q, kind, model_key, think, seed, req))
        probe = _render(cfg.closed_book_system, cfg.prompt_user, [], q.text, root)
        for model_key in cfg.models:
            for seed in cfg.probe.seeds:
                think = cfg.probe.thinking
                req = Request(
                    model=models.models[model_key].name, messages=probe, think=think, seed=seed,
                    decoding=models.decoding_for(think),
                )  # fmt: skip
                grid.append(GridItem(q, "probe", model_key, think, seed, req))
    return grid


def build_e4_grid(
    cfg: E4Config,
    models: ModelsConfig,
    questions: list[Question],
    contexts: dict[tuple[str, str], list[ContextItem]],
    splits: dict[str, str],
    split: str,
    root: Path,
    limit: int | None = None,
) -> list[GridItem]:
    """Per question: the same documents under every prompt; only the system prompt changes."""
    if len(cfg.evidence) != 1 or cfg.evidence[0] == EvidenceLevel.NONE:
        raise ValueError(f"E4 needs exactly one with-memo evidence level, got {cfg.evidence}")
    evidence = cfg.evidence[0].value
    chosen = sorted(
        (q for q in questions if splits[q.event_id] == split), key=lambda q: q.question_id
    )
    if limit is not None:
        chosen = chosen[:limit]
    grid: list[GridItem] = []
    for q in chosen:
        items = contexts[(q.question_id, evidence)]
        ids = tuple(i.source_id for i in items)
        for prompt, system_file in cfg.prompts.items():
            msgs = _render(system_file, cfg.prompt_user, items, q.text, root)
            for model_key in cfg.models:
                for think in cfg.thinking:
                    for seed in cfg.seeds:
                        req = Request(
                            model=models.models[model_key].name, messages=msgs, think=think,
                            seed=seed, decoding=models.decoding_for(think),
                        )  # fmt: skip
                        grid.append(GridItem(q, prompt, model_key, think, seed, req, ids))
    return grid


FAITHEVAL_SOURCE_ID = "1"  # each item has exactly one document


def build_faitheval_grid(
    cfg: FaithEvalConfig,
    models: ModelsConfig,
    data_dir: Path,
    root: Path,
    limit: int | None = None,
) -> list[GridItem]:
    items = _read_jsonl(data_dir / "faitheval" / "items.jsonl")
    items = sorted(items, key=lambda r: r["item_id"])[:limit]
    grid: list[GridItem] = []
    for it in items:
        q = ExternalQuestion(it["item_id"], it["item_id"], it["question"])
        docs = [ContextItem(source_id=FAITHEVAL_SOURCE_ID, text=it["context"])]
        msgs = _render(cfg.prompt_system, cfg.prompt_user, docs, q.text, root)
        for model_key in cfg.models:
            for think in cfg.thinking:
                for seed in cfg.seeds:
                    req = Request(
                        model=models.models[model_key].name, messages=msgs, think=think,
                        seed=seed, decoding=models.decoding_for(think),
                    )  # fmt: skip
                    grid.append(GridItem(q, it["set"], model_key, think, seed, req))
    return grid


def run_id_for(
    cfg: E1Config | E2Config | E4Config | FaithEvalConfig,
    models: ModelsConfig,
    split: str,
    limit: int | None,
) -> str:
    """Deterministic: the same (config, split, decoding, limit) always lands in the same folder.
    Endpoint URLs are excluded, so moving the server doesn't change the id."""
    basis = {
        "config": cfg.model_dump(mode="json"),
        "split": split,
        "limit": limit,
        "models": {k: models.models[k].name for k in cfg.models},
        "decoding": models.decoding.model_dump(mode="json"),
    }
    return f"{cfg.experiment}-{split}-{config_hash(basis)[:10]}"


# --------------------------------------------------------------------------- execution


async def _run_one(
    item: GridItem, client: VLLMClient, sem: asyncio.Semaphore, run_id: str, chash: str
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run_id,
        "config_hash": chash,
        "question_id": item.question.question_id,
        "event_id": item.question.event_id,
        "condition": item.condition,
        "model": item.model_key,
        "think": item.think,
        "seed": item.seed,
        "request_key": request_key(item.request),
    }
    if item.context_source_ids is not None:
        row["context_source_ids"] = list(item.context_source_ids)
    async with sem:
        try:
            response, cached = await client.complete(item.request)
        except InferenceError as exc:
            return {**row, "error": str(exc), "cached": False}
    return {
        **row,
        "error": None,
        "cached": cached,
        "content": response.content,
        "reasoning_content": response.reasoning_content,
        "finish_reason": response.finish_reason,
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "reasoning_tokens": response.reasoning_tokens,
    }


async def run_grid(
    grid: list[GridItem],
    clients: dict[str, VLLMClient],
    concurrency: int,
    run_id: str,
    chash: str,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    return await asyncio.gather(
        *(_run_one(item, clients[item.model_key], sem, run_id, chash) for item in grid)
    )


def run_experiment(
    config_path: Path,
    split: str,
    *,
    models_path: Path = Path("configs/models.yaml"),
    data_dir: Path = Path("data"),
    runs_dir: Path = Path("runs"),
    root: Path = Path("."),
    limit: int | None = None,
    clients: dict[str, VLLMClient] | None = None,
) -> dict[str, Any]:
    """Run (or resume) one experiment. Returns counts: total, cached, new, errors."""
    cfg = load_experiment_config(config_path)
    if not isinstance(cfg, E1Config | E2Config | E4Config | FaithEvalConfig):
        raise NotImplementedError(f"ov run supports e1, e2, e4, faitheval; got {cfg.experiment}")
    models = load_models_config(models_path)
    check_model_keys(cfg, models)

    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    if isinstance(cfg, FaithEvalConfig):
        grid = build_faitheval_grid(cfg, models, data_dir, root, limit)
    elif isinstance(cfg, E2Config):
        grid = build_e2_grid(cfg, models, data_dir, splits, split, root, limit)
    else:
        contexts = read_contexts(data_dir / "contexts" / "e1.jsonl")  # E4 reuses E1's documents
        questions = read_questions(data_dir / "questions" / "questions.jsonl")
        if isinstance(cfg, E1Config) and EvidenceLevel.BM25 in cfg.evidence:
            contexts.update(bm25_contexts(questions, data_dir))
        build = build_e4_grid if isinstance(cfg, E4Config) else build_grid
        grid = build(cfg, models, questions, contexts, splits, split, root, limit)

    run_id = run_id_for(cfg, models, split, limit)
    chash = config_hash({"config": cfg.model_dump(mode="json"), "split": split, "limit": limit})
    cache = DiskCache(runs_dir / "cache" / "responses.jsonl")
    if clients is None:
        clients = {k: VLLMClient(models.models[k].base_url, cache) for k in cfg.models}

    rows = asyncio.run(run_grid(grid, clients, cfg.concurrency, run_id, chash))

    out = runs_dir / cfg.experiment / run_id
    out.mkdir(parents=True, exist_ok=True)
    with (out / "raw.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    summary = {
        "run_id": run_id,
        "config_hash": chash,
        "split": split,
        "total": len(rows),
        "cached": sum(1 for r in rows if r["cached"]),
        "new": sum(1 for r in rows if not r["cached"] and not r["error"]),
        "errors": sum(1 for r in rows if r["error"]),
        "path": str(out),
    }
    (out / "meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
