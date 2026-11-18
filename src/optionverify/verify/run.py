"""Apply the E3 verifiers to cached E1 outputs (docs/EXPERIMENTS.md E3). No regeneration.

    uv run ov verify --run runs/e1/<run_id> --config configs/e3.yaml

Writes runs/e1/<run_id>/verdicts.parquet: one row per (E1 answer, verifier) saying keep or
withhold. Each verifier sees only the question, the asserted answer, the cited source and
quote, and the documents that were in context. It never touches labels, so this step runs
before and independently of scoring; `ov score` + `ov e3-report` apply the verdicts.

A withheld answer later becomes UNKNOWN; a verifier never substitutes another value.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from optionverify.parsing.parse_output import parse_output
from optionverify.schemas import ContextItem, Question
from optionverify.verify.quote_check import VerifierDecision, quote_check
from optionverify.verify.typed_verifier import typed_check

KEY = ["run_id", "question_id", "condition", "model", "think", "seed"]

Verifier = Callable[[Question, Any, str | None, str | None, list[ContextItem]], VerifierDecision]


def make_verifiers(quote_match_threshold: float) -> dict[str, Verifier]:
    return {
        "v0": lambda q, ans, sid, quote, ctx: VerifierDecision(True, "no verification", None),
        "v1": lambda q, ans, sid, quote, ctx: quote_check(
            ans, sid, quote, ctx, field=q.field, threshold=quote_match_threshold, question=q.text
        ),
        "v2": lambda q, ans, sid, quote, ctx: typed_check(
            ans, sid, ctx, question=q.text, field_=q.field
        ),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_run(
    run_dir: Path,
    *,
    verifiers: list[str],
    conditions: list[str],
    quote_match_threshold: float = 90.0,
    data_dir: Path = Path("data"),
) -> Path:
    exp = run_dir.parent.name
    questions = {
        r["question_id"]: Question.model_validate(r)
        for r in _read_jsonl(data_dir / "questions" / "questions.jsonl")
    }
    contexts = {
        (r["question_id"], r["condition"]): [ContextItem.model_validate(i) for i in r["items"]]
        for r in _read_jsonl(data_dir / "contexts" / f"{exp}.jsonl")
    }
    available = make_verifiers(quote_match_threshold)
    unknown = [v for v in verifiers if v not in available]
    if unknown:
        raise ValueError(f"verifiers {unknown} are not implemented (have {sorted(available)})")

    rows = []
    for raw in _read_jsonl(run_dir / "raw.jsonl"):
        if raw["condition"] not in conditions:
            continue
        q = questions[raw["question_id"]]
        ctx = contexts[(raw["question_id"], raw["condition"])]
        if raw.get("error"):
            parsed = None
        else:
            parsed = parse_output(raw.get("content"), raw.get("finish_reason"), q.field)
        base = {k: raw[k] for k in KEY}
        for name in verifiers:
            if parsed is None or parsed.status != "ok":
                # Nothing was asserted, so there is nothing to withhold; the row stays an
                # invalid_json / truncated failure in every denominator.
                decision = VerifierDecision(True, "no parsed answer", None)
            else:
                decision = available[name](q, parsed.answer, parsed.source_id, parsed.quote, ctx)
            rows.append(
                {**base, "verifier": name, "keep": decision.keep, "reason": decision.reason,
                 "score": decision.score}
            )  # fmt: skip
    out = run_dir / "verdicts.parquet"
    pd.DataFrame(rows).to_parquet(out, index=False)
    return out
