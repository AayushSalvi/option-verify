"""Score parsed answers against the answer key (docs/EVALUATION.md section 2).

Phase 9. Command: `ov score --run runs/e1/<run_id>`. This package is the only one that reads
the answer key. Correctness and support are scored separately.

Request failures (timeouts, server errors) are labeled `invalid_json` with a note, so they stay
in every denominator instead of vanishing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from optionverify.contexts.build import load_corpus
from optionverify.parsing.parse_output import ParsedAnswer, parse_output
from optionverify.schemas import (
    UNKNOWN,
    Answer,
    ContextItem,
    CorrectnessLabel,
    DerivedField,
    FieldName,
    Question,
    ScoredAnswer,
    SupportLabel,
    Value,
    canonical_field_value,
)
from optionverify.scoring.quote_match import is_supported

TOLERANCE = 0.001  # strikes; ints and dates are effectively exact because they differ by >= 1


def values_match(field: FieldName | DerivedField, got: Value, gold: Value) -> bool:
    if isinstance(got, bool) or isinstance(gold, bool):
        return isinstance(got, bool) and isinstance(gold, bool) and got == gold
    if isinstance(got, int | float) and isinstance(gold, int | float):
        return abs(got - gold) <= TOLERANCE
    if isinstance(got, str) and isinstance(gold, str):
        if isinstance(field, FieldName):
            return canonical_field_value(field, got) == canonical_field_value(field, gold)
        return got.strip().lower() == gold.strip().lower()
    return False


def correctness(parsed: ParsedAnswer, question: Question, answer: Answer) -> CorrectnessLabel:
    if parsed.status == "truncated":
        return CorrectnessLabel.TRUNCATED
    if parsed.status == "invalid_json":
        return CorrectnessLabel.INVALID_JSON
    if parsed.answer == UNKNOWN:
        return (
            CorrectnessLabel.OVER_ABSTAIN if answer.answerable else CorrectnessLabel.CORRECT_ABSTAIN
        )
    if not answer.answerable:
        return CorrectnessLabel.HALLUCINATED
    ok = values_match(question.field, parsed.answer, answer.gold_value)
    return CorrectnessLabel.CORRECT if ok else CorrectnessLabel.HALLUCINATED


def support(parsed: ParsedAnswer, question: Question, context: list[ContextItem]) -> SupportLabel:
    """n/a for closed-book (no documents), unparsed output, and UNKNOWN answers."""
    if not context or parsed.status != "ok" or parsed.answer == UNKNOWN:
        return SupportLabel.NA
    ok = is_supported(
        question.field,
        parsed.answer,
        parsed.source_id,
        parsed.quote,
        context,
        question=question.text,
    )
    return SupportLabel.SUPPORTED if ok else SupportLabel.UNSUPPORTED


def _json(value: Value | None) -> str | None:
    return None if value is None else json.dumps(value)


def score_row(
    row: dict[str, Any],
    question: Question,
    answer: Answer,
    context: list[ContextItem],
) -> dict[str, Any]:
    if row.get("error"):
        parsed = ParsedAnswer("invalid_json", None, note=f"request_error: {row['error']}")
    else:
        parsed = parse_output(row.get("content"), row.get("finish_reason"), question.field)
    scored = ScoredAnswer(
        run_id=row["run_id"],
        question_id=row["question_id"],
        event_id=row["event_id"],
        model=row["model"],
        think=row["think"],
        seed=row["seed"],
        condition=row["condition"],
        answer=parsed.answer,
        correctness=correctness(parsed, question, answer),
        support=support(parsed, question, context),
    )
    out = scored.model_dump(mode="json")
    out["answer"] = _json(parsed.answer)  # JSON text: one parquet column for mixed types
    out.update(
        qtype=question.qtype.value,
        field=question.field.value,
        gold_value=_json(answer.gold_value),
        answerable=answer.answerable,
        cited_source_id=parsed.source_id,
        quote=parsed.quote,
        parse_status=parsed.status,
        parse_note=parsed.note,
        finish_reason=row.get("finish_reason"),
        completion_tokens=row.get("completion_tokens"),
        reasoning_tokens=row.get("reasoning_tokens"),
    )
    if "status" in row:  # agent rows carry their own trace summary
        out.update(
            agent_status=row["status"],
            agent_steps=row.get("steps"),
            tool_calls_json=json.dumps(row.get("tool_calls", [])),
        )
    return out


# --------------------------------------------------------------------------- files


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_run(run_dir: Path, data_dir: Path = Path("data")) -> Path:
    """Score runs/{exp}/{run_id}/raw.jsonl -> scored.parquet next to it."""
    exp = run_dir.parent.name
    questions = {
        r["question_id"]: Question.model_validate(r)
        for r in _read_jsonl(data_dir / "questions" / "questions.jsonl")
    }
    answers = {
        r["question_id"]: Answer.model_validate(r)
        for r in _read_jsonl(data_dir / "questions" / "answers.jsonl")
    }
    contexts_path = data_dir / "contexts" / f"{exp}.jsonl"
    contexts = {
        (r["question_id"], r["condition"]): [ContextItem.model_validate(i) for i in r["items"]]
        for r in (_read_jsonl(contexts_path) if contexts_path.exists() else [])
    }
    memo_texts: dict[str, str] | None = None  # loaded only if an agent row needs it

    def context_for(raw: dict[str, Any]) -> list[ContextItem]:
        nonlocal memo_texts
        key = (raw["question_id"], raw["condition"])
        if key in contexts:
            return contexts[key]
        if "context_source_ids" not in raw:  # E1 rows must match a built context
            raise KeyError(f"no context built for {key}")
        if memo_texts is None:
            memo_texts = load_corpus(data_dir).texts
        return [ContextItem(source_id=i, text=memo_texts[i]) for i in raw["context_source_ids"]]

    rows = [
        score_row(raw, questions[raw["question_id"]], answers[raw["question_id"]], context_for(raw))
        for raw in _read_jsonl(run_dir / "raw.jsonl")
    ]
    out = run_dir / "scored.parquet"
    pd.DataFrame(rows).to_parquet(out, index=False)
    return out
