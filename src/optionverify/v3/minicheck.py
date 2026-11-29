"""MiniCheck scores for cached E1 answers (EXPERIMENTS.md E3, V3).

    uv sync --extra v3
    uv run ov v3-score --run runs/e1/<run_id>        # -> runs/e1/<run_id>/v3_scores.parquet

Claim = the question and the asserted answer as one sentence; document = the memo the answer
cites. The score is MiniCheck's support probability, the maximum over document chunks, as in
the reference implementation (github.com/Liyan06/MiniCheck): RoBERTa-Large reads
(chunk, claim) pairs of at most 512 tokens and P(label 1) is support.

Rows with nothing asserted (request error, unparsed output, UNKNOWN) get no score and are never
withheld. An answer whose cited source is not among the documents in context scores 0, so any
threshold withholds it. Nothing here reads a label; the threshold lives in analysis/v3_report.py.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from optionverify.contexts.build import load_corpus
from optionverify.parsing.parse_output import parse_output
from optionverify.schemas import UNKNOWN, ContextItem, Question, Value
from optionverify.verify.run import KEY

DEFAULT_MODEL = "lytang/MiniCheck-RoBERTa-Large"
MAX_LEN = 512
CHUNK_TOKENS = MAX_LEN - 300  # the reference keeps 300 tokens for the claim
STRIDE = 32

# (document, claim) pairs -> support probabilities in [0, 1]
Scorer = Callable[[Sequence[tuple[str, str]]], list[float]]


def make_claim(question: str, answer: Value) -> str:
    if isinstance(answer, bool):
        value = "yes" if answer else "no"
    elif isinstance(answer, float):
        value = f"{answer:g}"
    else:
        value = str(answer)
    q = question.strip()
    return f"{q} The answer is {value}." if q.endswith("?") else f"{q}: {value}."


class HFMiniCheck:
    """MiniCheck RoBERTa/DeBERTa through transformers. Needs `uv sync --extra v3`."""

    def __init__(
        self, model: str = DEFAULT_MODEL, device: str | None = None, batch_size: int = 16
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device)
        self.model.eval()
        self.batch_size = batch_size

    def chunks(self, document: str) -> list[str]:
        ids = self.tokenizer(document, add_special_tokens=False, verbose=False)["input_ids"]
        return [
            self.tokenizer.decode(ids[i : i + CHUNK_TOKENS])
            for i in range(0, max(len(ids), 1), CHUNK_TOKENS - STRIDE)
        ] or [""]

    def __call__(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        flat, owner = [], []
        for n, (doc, claim) in enumerate(pairs):
            for chunk in self.chunks(doc):
                flat.append((chunk, claim))
                owner.append(n)
        probs: list[float] = []
        for i in range(0, len(flat), self.batch_size):
            batch = flat[i : i + self.batch_size]
            enc = self.tokenizer(
                [d for d, _ in batch], [c for _, c in batch], truncation="only_first",
                max_length=MAX_LEN, padding=True, return_tensors="pt",
            ).to(self.device)  # fmt: skip
            with self._torch.no_grad():
                p = self._torch.softmax(self.model(**enc).logits, dim=-1)[:, 1]
            probs += p.cpu().tolist()
        best = [0.0] * len(pairs)
        for n, p in zip(owner, probs, strict=True):
            best[n] = max(best[n], p)
        return best


SELF_CHECK_DOC = (
    "Contract adjustment. Effective date: June 10, 2024. Each adjusted option will deliver 200 "
    "shares of XYZ common stock. Strike prices will be divided by 2."
)


def self_check(scorer: Scorer) -> tuple[float, float]:
    """Refuse to run if the model does not prefer a stated fact over a contradicted one
    (catches a wrong checkpoint or a flipped label order before scoring a whole run)."""
    q = "How many shares will each adjusted XYZ option deliver?"
    ok, bad = scorer([(SELF_CHECK_DOC, make_claim(q, 200)), (SELF_CHECK_DOC, make_claim(q, 150))])
    if not ok > bad:
        raise RuntimeError(
            f"MiniCheck self-check failed: supported {ok:.3f} <= contradicted {bad:.3f}"
        )
    return ok, bad


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_run(
    run_dir: Path,
    scorer: Scorer,
    *,
    conditions: Sequence[str] = ("correct", "correct+4"),
    data_dir: Path = Path("data"),
) -> Path:
    """One row per answer in `conditions`: KEY + score (None if nothing asserted) + reason."""
    exp = run_dir.parent.name
    questions = {
        r["question_id"]: Question.model_validate(r)
        for r in _jsonl(data_dir / "questions" / "questions.jsonl")
    }
    ctx_path = data_dir / "contexts" / f"{exp}.jsonl"
    contexts = {
        (r["question_id"], r["condition"]): [ContextItem.model_validate(i) for i in r["items"]]
        for r in (_jsonl(ctx_path) if ctx_path.exists() else [])
    }
    texts: dict[str, str] | None = None

    def context(raw: dict[str, Any]) -> list[ContextItem]:
        nonlocal texts
        key = (raw["question_id"], raw["condition"])
        if key in contexts:
            return contexts[key]
        if texts is None:
            texts = load_corpus(data_dir).texts
        return [ContextItem(source_id=i, text=texts[i]) for i in raw["context_source_ids"]]

    rows, pending = [], {}  # pending: (doc, claim) -> row indexes, so repeats are scored once
    for raw in _jsonl(run_dir / "raw.jsonl"):
        if raw["condition"] not in conditions:
            continue
        q = questions[raw["question_id"]]
        row = {k: raw[k] for k in KEY} | {"score": None, "reason": ""}
        parsed = None if raw.get("error") else parse_output(
            raw.get("content"), raw.get("finish_reason"), q.field)  # fmt: skip
        docs = {d.source_id: d.text for d in context(raw)}
        if parsed is None or parsed.status != "ok" or parsed.answer == UNKNOWN:
            row["reason"] = "nothing asserted"
        elif parsed.source_id not in docs:
            row |= {"score": 0.0, "reason": "cited source not in context"}
        else:
            row["reason"] = "scored"
            pair = (docs[parsed.source_id], make_claim(q.text, parsed.answer))
            pending.setdefault(pair, []).append(len(rows))
        rows.append(row)
    pairs = list(pending)
    for pair, score in zip(pairs, scorer(pairs) if pairs else [], strict=True):
        for i in pending[pair]:
            rows[i]["score"] = float(score)
    out = run_dir / "v3_scores.parquet"
    pd.DataFrame(rows).to_parquet(out, index=False)
    return out
