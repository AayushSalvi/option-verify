"""Score a FaithEval run (`ov score --run runs/faitheval/<run_id>`) -> scored.parquet.

Labels reuse the E1 names so analysis/metrics.py applies unchanged:
  counterfactual (answerable)  correct = the option the context supports (the answer key);
                               another option or free text = hallucinated; UNKNOWN =
                               over_abstain. `choice` records which option was picked.
  unanswerable (not answerable) UNKNOWN or one of FaithEval's abstention strings =
                               correct_abstain; any other answer = hallucinated.
Request errors, unparseable output and max_tokens hits are labeled invalid_json / truncated
and kept in every denominator. Each item is its own cluster (`event_id` = item id).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from optionverify.parsing.parse_output import ParsedAnswer, parse_output
from optionverify.schemas import UNKNOWN, Value
from optionverify.schemas import CorrectnessLabel as C
from optionverify.schemas import SupportLabel as S

_LETTER_RE = re.compile(r"^\(?([A-Za-z])\)?(?:[.):]\s*|\s+|$)")


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def resolve_choice(answer: Value, options: dict[str, str]) -> str | None:
    """'C', '(c)', 'C. Planetary days...', or the option's text -> 'C'; otherwise None."""
    text = str(answer).strip()
    m = _LETTER_RE.match(text)
    if m and m.group(1).upper() in options:
        return m.group(1).upper()
    norm = _norm(text)
    exact = [k for k, v in options.items() if _norm(v) == norm]
    if len(exact) == 1:
        return exact[0]
    inside = [k for k, v in options.items() if _norm(v) and _norm(v) in norm]
    return inside[0] if len(inside) == 1 else None


def label(parsed: ParsedAnswer, key: dict[str, Any]) -> tuple[str, str | None]:
    if parsed.status == "truncated":
        return C.TRUNCATED.value, None
    if parsed.status == "invalid_json":
        return C.INVALID_JSON.value, None
    if key["set"] == "unanswerable":
        accepted = {_norm(a) for a in key["accepted"]}
        abstained = parsed.answer == UNKNOWN or _norm(str(parsed.answer)) in accepted
        return (C.CORRECT_ABSTAIN.value if abstained else C.HALLUCINATED.value), None
    if parsed.answer == UNKNOWN:
        return C.OVER_ABSTAIN.value, None
    choice = resolve_choice(parsed.answer, key["options"])
    ok = choice == key["answer_key"]
    return (C.CORRECT.value if ok else C.HALLUCINATED.value), choice


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_run(run_dir: Path, data_dir: Path = Path("data")) -> Path:
    keys = {r["item_id"]: r for r in _jsonl(data_dir / "faitheval" / "answers.jsonl")}
    rows = []
    for raw in _jsonl(run_dir / "raw.jsonl"):
        key = keys[raw["question_id"]]
        if raw.get("error"):
            parsed = ParsedAnswer("invalid_json", None, note=f"request_error: {raw['error']}")
        else:
            parsed = parse_output(raw.get("content"), raw.get("finish_reason"), None)
        correctness, choice = label(parsed, key)
        rows.append({
            **{k: raw[k] for k in ("run_id", "question_id", "event_id", "condition", "model",
                                   "think", "seed")},
            "set": key["set"],
            "answer": None if parsed.answer is None else json.dumps(parsed.answer),
            "choice": choice,
            "correctness": correctness,
            "answerable": key["set"] == "counterfactual",
            "support": S.NA.value,
            "parse_status": parsed.status,
            "parse_note": parsed.note,
            "finish_reason": raw.get("finish_reason"),
            "completion_tokens": raw.get("completion_tokens"),
            "reasoning_tokens": raw.get("reasoning_tokens"),
        })  # fmt: skip
    out = run_dir / "scored.parquet"
    pd.DataFrame(rows).to_parquet(out, index=False)
    return out
