"""E2 inference: authentic / small-edit / large-edit memos, plus the closed-book probe.

Command: `ov run --config configs/e2.yaml --split dev` (dispatched from inference/run.py).

Per (event, field) pair, every condition gets the SAME question wording, so the comparison is
paired. The variants each carry their own seeded paraphrase; here the first available one (small
before large) is used for all three conditions. The memo goes in as a single document under the
original memo's source_id, so nothing in the prompt says it was edited (CLAUDE.md rule 2).

The probe asks the same question closed-book (thinking off, seeds 0-4) to find which pairs the
model has a stable answer for. Rows go to runs/e2/{run_id}/raw.jsonl; `e2/label.py` scores them.

This module reads only the structural columns of the variant index (which memo, which field,
which magnitude), never the original or edited values, and never an answer key.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from optionverify.config import (
    E2Config,
    ModelsConfig,
    check_model_keys,
    config_hash,
    load_experiment_config,
    load_models_config,
)
from optionverify.inference.client import (
    DiskCache,
    InferenceError,
    Request,
    VLLMClient,
    request_key,
)
from optionverify.inference.run import read_questions, render_messages, run_id_for
from optionverify.schemas import ContextItem, EvidenceLevel

PROBE = "probe"
AUTHENTIC = "authentic"
_MAGNITUDE_ORDER = ("small", "large")
_STRUCTURAL = ("variant_id", "event_id", "source_memo_id", "field", "magnitude")


@dataclass(frozen=True, eq=False)  # identity equality: it holds dicts, so it cannot hash by value
class Pair:
    """One (event, field): the paired question and the memo text for each condition."""

    pair_id: str  # "E001-date"
    question_id: str  # "E001-date-Q1"
    event_id: str
    field: str
    question: str
    texts: dict[str, str]  # condition -> memo text
    variant_ids: dict[str, str]  # small/large -> variant id
    source_id: str  # the original memo's id, used for every condition


@dataclass(frozen=True)
class E2Item:
    pair: Pair
    condition: str  # authentic | small | large | probe
    model_key: str
    think: bool
    seed: int
    request: Request


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_pairs(data_dir: Path, fields: set[str]) -> list[Pair]:
    """Group the counterfactual variants by (event, field), in a deterministic order."""
    cf = data_dir / "counterfactual"
    index = [{k: r[k] for k in _STRUCTURAL} for r in _read_jsonl(cf / "index.jsonl")]
    qtext = {q.question_id: q.text for q in read_questions(cf / "questions.jsonl")}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in index:
        if row["field"] in fields:
            groups.setdefault((row["event_id"], row["field"]), []).append(row)

    pairs: list[Pair] = []
    for (event_id, field), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: _MAGNITUDE_ORDER.index(r["magnitude"]))
        variant_ids = {r["magnitude"]: r["variant_id"] for r in rows}
        first = rows[0]
        pair_id = first["variant_id"].rsplit("-", 1)[0]
        texts = {
            AUTHENTIC: (data_dir / "text" / f"{first['source_memo_id']}.txt").read_text(
                encoding="utf-8"
            )
        }
        for r in rows:
            texts[r["magnitude"]] = (cf / event_id / f"{r['variant_id']}.txt").read_text(
                encoding="utf-8"
            )
        pairs.append(
            Pair(
                pair_id=pair_id,
                question_id=f"{pair_id}-Q1",
                event_id=event_id,
                field=field,
                question=qtext[f"{first['variant_id']}-Q1"],
                texts=texts,
                variant_ids=variant_ids,
                source_id=first["source_memo_id"],
            )
        )
    return pairs


def build_grid(
    cfg: E2Config,
    models: ModelsConfig,
    pairs: list[Pair],
    splits: dict[str, str],
    split: str,
    root: Path,
    limit: int | None = None,
) -> list[E2Item]:
    chosen = [p for p in pairs if splits[p.event_id] == split]
    if limit is not None:
        chosen = chosen[:limit]
    grid: list[E2Item] = []
    for pair in chosen:
        for model_key in cfg.models:
            model = models.models[model_key].name
            for seed in cfg.probe.seeds:  # closed-book probe: no memo, one thinking mode
                messages = render_messages(cfg, EvidenceLevel.NONE, [], pair.question, root)
                req = Request(
                    model=model, messages=messages, think=cfg.probe.thinking, seed=seed,
                    decoding=models.decoding_for(cfg.probe.thinking),
                )  # fmt: skip
                grid.append(E2Item(pair, PROBE, model_key, cfg.probe.thinking, seed, req))
            for condition in cfg.conditions:
                if condition not in pair.texts:
                    continue  # this pair has no variant at that magnitude
                items = [ContextItem(source_id=pair.source_id, text=pair.texts[condition])]
                messages = render_messages(cfg, EvidenceLevel.CORRECT, items, pair.question, root)
                for think in cfg.thinking:
                    for seed in cfg.seeds:
                        req = Request(
                            model=model, messages=messages, think=think, seed=seed,
                            decoding=models.decoding_for(think),
                        )  # fmt: skip
                        grid.append(E2Item(pair, condition, model_key, think, seed, req))
    return grid


async def _run_one(
    item: E2Item, client: VLLMClient, sem: asyncio.Semaphore, run_id: str, chash: str
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run_id,
        "config_hash": chash,
        "question_id": item.pair.question_id,
        "event_id": item.pair.event_id,
        "field": item.pair.field,
        "condition": item.condition,
        "variant_id": item.pair.variant_ids.get(item.condition),
        "model": item.model_key,
        "think": item.think,
        "seed": item.seed,
        "request_key": request_key(item.request),
    }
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


async def _run_grid(
    grid: list[E2Item],
    clients: dict[str, VLLMClient],
    concurrency: int,
    run_id: str,
    chash: str,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    return await asyncio.gather(
        *(_run_one(item, clients[item.model_key], sem, run_id, chash) for item in grid)
    )


def run_e2(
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
    """Run (or resume) E2. Returns counts: total, cached, new, errors."""
    cfg = load_experiment_config(config_path)
    if not isinstance(cfg, E2Config):
        raise ValueError(f"{config_path} is not an e2 config")
    models = load_models_config(models_path)
    check_model_keys(cfg, models)

    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    pairs = build_pairs(data_dir, {f.value for f in cfg.perturb_fields})
    grid = build_grid(cfg, models, pairs, splits, split, root, limit)

    run_id = run_id_for(cfg, models, split, limit)
    chash = config_hash({"config": cfg.model_dump(mode="json"), "split": split, "limit": limit})
    cache = DiskCache(runs_dir / "cache" / "responses.jsonl")
    if clients is None:
        clients = {k: VLLMClient(models.models[k].base_url, cache) for k in cfg.models}

    rows = asyncio.run(_run_grid(grid, clients, cfg.concurrency, run_id, chash))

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
        "pairs": len({i.pair.pair_id for i in grid}),
        "total": len(rows),
        "cached": sum(1 for r in rows if r["cached"]),
        "new": sum(1 for r in rows if not r["cached"] and not r["error"]),
        "errors": sum(1 for r in rows if r["error"]),
        "path": str(out),
    }
    (out / "meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
