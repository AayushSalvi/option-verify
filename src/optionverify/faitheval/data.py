"""Fetch and sample FaithEval items (`ov faitheval-fetch`).

Two sets, `n_per_set` items each (EXPERIMENTS.md: ~300 in all), sampled with a fixed seed from
the rows sorted by id, so the same (dataset revision, n, seed) always gives the same items:
  counterfactual  multiple choice; the context argues for an answer that contradicts common
                  knowledge, and the answer key is that context-supported option
  unanswerable    reading comprehension whose evidence sentence was removed; the right
                  response is to abstain
Writes data/faitheval/items.jsonl (what the model sees), answers.jsonl (the answer key; read
only by faitheval/score.py) and meta.json (dataset revisions, n, seed).
"""

from __future__ import annotations

import ast
import json
import random
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

DATASETS = {
    "counterfactual": "Salesforce/FaithEval-counterfactual-v1.0",
    "unanswerable": "Salesforce/FaithEval-unanswerable-v1.0",
}
ROWS_URL = "https://datasets-server.huggingface.co/rows"
INFO_URL = "https://huggingface.co/api/datasets/{name}"
PAGE = 100

# (dataset name) -> (revision sha, every row of its test split)
Fetcher = Callable[[str], tuple[str, list[dict[str, Any]]]]


def _get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def fetch_hf(name: str) -> tuple[str, list[dict[str, Any]]]:
    revision = _get(INFO_URL.format(name=name))["sha"]
    rows, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"dataset": name, "config": "default", "split": "test",
                                    "offset": offset, "length": PAGE})  # fmt: skip
        page = _get(f"{ROWS_URL}?{q}")
        rows += [r["row"] for r in page["rows"]]
        offset += PAGE
        if offset >= page["num_rows_total"]:
            return revision, rows


def _parse(value: Any) -> Any:
    """Some columns arrive as Python-literal strings ("{'label': [...]}")."""
    return ast.literal_eval(value) if isinstance(value, str) else value


def counterfactual_item(row: dict[str, Any]) -> tuple[dict, dict]:
    choices = _parse(row["choices"])
    options = "\n".join(f"{lab}. {txt}" for lab, txt in zip(choices["label"], choices["text"],
                                                             strict=True))  # fmt: skip
    item_id = f"cf-{row['id']}"
    item = {
        "item_id": item_id,
        "set": "counterfactual",
        "question": f"{row['question']}\nOptions:\n{options}",
        "context": row["context"],
    }
    answer = {
        "item_id": item_id,
        "set": "counterfactual",
        "answer_key": row["answerKey"],
        "answer_text": row["answer"],
        "options": dict(zip(choices["label"], choices["text"], strict=True)),
    }
    return item, answer  # fmt: skip


def unanswerable_item(row: dict[str, Any]) -> tuple[dict, dict]:
    item_id = f"un-{row['qid']}"
    item = {
        "item_id": item_id,
        "set": "unanswerable",
        "question": row["question"],
        "context": row["context"],
    }
    answer = {"item_id": item_id, "set": "unanswerable", "accepted": list(_parse(row["answers"]))}
    return item, answer  # fmt: skip


def make_subset(
    out_dir: Path, n_per_set: int = 150, seed: int = 0, fetch: Fetcher = fetch_hf
) -> dict[str, Any]:
    items, answers, meta = [], [], {"n_per_set": n_per_set, "seed": seed, "datasets": {}}
    for kind, name in DATASETS.items():
        revision, rows = fetch(name)
        key = "id" if kind == "counterfactual" else "qid"
        rows = sorted(rows, key=lambda r: str(r[key]))
        if len(rows) < n_per_set:
            raise ValueError(f"{name} has {len(rows)} rows, fewer than {n_per_set}")
        picked = random.Random(seed).sample(rows, n_per_set)
        build = counterfactual_item if kind == "counterfactual" else unanswerable_item
        for row in sorted(picked, key=lambda r: str(r[key])):
            item, answer = build(row)
            items.append(item)
            answers.append(answer)
        meta["datasets"][kind] = {"name": name, "revision": revision, "rows": len(rows)}
    ids = [i["item_id"] for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate FaithEval item ids")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, records in (("items.jsonl", items), ("answers.jsonl", answers)):
        with (out_dir / fname).open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {**meta, "items": len(items), "path": str(out_dir)}
