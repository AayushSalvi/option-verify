"""Parse the model's JSON answer and normalize values (docs/EVALUATION.md section 1).

Takes the LAST top-level JSON object in `content` (never `reasoning_content`). Output that
cannot be parsed is `invalid_json`; output that hit max_tokens is `truncated`. Neither is
dropped: both stay in every denominator and count as noncorrect.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from dateutil import parser as dateparser

from optionverify.schemas import (
    RATIO_RE,
    UNKNOWN,
    DerivedField,
    FieldName,
    QuestionField,
    SilentField,
    Value,
    canonical_field_value,
)

Status = Literal["ok", "invalid_json", "truncated"]

_FENCE_RE = re.compile(r"```(?:json|JSON)?")
# "divided by 2", "reduced by $1.50", "dividing each old strike price by 3.00"
_RULE_RE = re.compile(
    r"(divid\w*|reduc\w*)\b(?:\W+\w+){0,5}?\W+by\s+\$?\s*(\d+(?:\.\d+)?)", re.IGNORECASE
)
_NO_CHANGE = {"none", "no change", "unchanged", "no adjustment", "not adjusted", "no"}
# A sentence saying nothing changes: "No Contract Adjustment for the ARCH Dividend",
# "strike prices are not adjusted for the $1.47 dividend".
_NO_CHANGE_RE = re.compile(
    r"\b(?:no\s+(?:contract\s+)?(?:adjustments?|changes?)"
    r"|(?:will\s+)?not\s+(?:be\s+)?(?:adjusted|changed)|unchanged)\b",
    re.IGNORECASE,
)
_TRUE = {"yes", "true", "y"}
_FALSE = {"no", "false", "n"}
_NUMBER_NOISE_RE = re.compile(r"(?i)\b(shares?|contracts?|usd|dollars?|x)\b")
_NUMBER_RE = re.compile(r"^[-+]?\d+(\.\d+)?$")
_NUMBER_IN_TEXT_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_LEADING_BOOL_RE = re.compile(r"^(yes|no|true|false)\b", re.IGNORECASE)

_NUMERIC = {
    FieldName.NEW_DELIVERABLE_SHARES,
    FieldName.NEW_MULTIPLIER,
    FieldName.CONTRACTS_PER_ORIGINAL,
}


@dataclass(frozen=True)
class ParsedAnswer:
    status: Status
    answer: Value | None  # normalized; None unless status == "ok"
    source_id: str | None = None
    quote: str | None = None
    note: str = ""  # why a parse failed, for pilot review


# --------------------------------------------------------------------------- extraction


def last_json_object(text: str) -> dict | None:
    """The last balanced top-level {...} in text that parses as a JSON object."""
    found: dict | None = None
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    found = obj
    return found


# --------------------------------------------------------------------------- normalization


def _to_number(text: str) -> float | None:
    cleaned = _NUMBER_NOISE_RE.sub("", text).replace("$", "").replace(",", "").strip()
    return float(cleaned) if _NUMBER_RE.match(cleaned) else None


def _single_number(text: str) -> float | None:
    """The number in a sentence that contains exactly one ("100 ACM Research ... Shares").
    Two or more different numbers are ambiguous, so None (never pick one)."""
    found = {float(t.replace(",", "")) for t in _NUMBER_IN_TEXT_RE.findall(text)}
    return found.pop() if len(found) == 1 else None


def _to_bool(value: Value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower().rstrip(".")
        if v in _TRUE:
            return True
        if v in _FALSE:
            return False
        m = _LEADING_BOOL_RE.match(v)  # "No, the strike prices were not adjusted."
        if m:
            return m[1].lower() in ("yes", "true")
    return None


def _to_iso_date(text: str) -> str | None:
    try:
        return dateparser.parse(text, fuzzy=False).date().isoformat()
    except (ValueError, OverflowError, TypeError):
        return None


def normalize_answer(raw: Value, field: QuestionField | None) -> Value:
    """One canonical spelling per meaning. Values that can't be normalized are returned
    stripped (so they simply fail to match gold) rather than invented."""
    if isinstance(raw, str) and raw.strip().lower() == "unknown":
        return UNKNOWN
    if field is None:  # field-agnostic (the agent only sees free text): numbers and dates only
        if isinstance(raw, str):
            num = _to_number(raw)
            if num is not None:
                return num
            return _to_iso_date(raw) if re.search(r"\d{4}", raw) else raw.strip()
        return raw
    if field in _NUMERIC or isinstance(field, DerivedField | SilentField):
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, int | float):
            return raw
        num = _to_number(raw)
        if num is None:
            num = _single_number(raw)
        return num if num is not None else raw.strip()
    if field in (FieldName.STRIKE_CHANGES, FieldName.CASH_IN_LIEU):
        b = _to_bool(raw)
        return b if b is not None else (raw.strip() if isinstance(raw, str) else raw)
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if field == FieldName.ADJUSTMENT_RATIO:
        text = re.sub(r"(\d)\s*:\s*(\d)", r"\1 for \2", text)  # "2:1" -> "2 for 1"
        out = canonical_field_value(field, text)
        return out if isinstance(out, str) and RATIO_RE.match(out) else text
    if field == FieldName.STRIKE_DIVISOR_OR_REDUCTION:
        if text.lower().rstrip(".") in _NO_CHANGE:
            return "none"
        m = _RULE_RE.search(text)
        if m:
            verb = "divide" if m[1].lower().startswith("divid") else "reduce"
            return canonical_field_value(field, f"{verb} by {m[2]}")
        if _NO_CHANGE_RE.search(text):
            return "none"
        return canonical_field_value(field, text)
    if field == FieldName.EFFECTIVE_DATE:
        return _to_iso_date(text) or text
    if field == FieldName.NEW_OPTION_SYMBOL:
        return text.upper()
    return text


# --------------------------------------------------------------------------- entry point


def parse_output(
    content: str | None,
    finish_reason: str | None,
    field: QuestionField | None,
) -> ParsedAnswer:
    if finish_reason == "length":
        return ParsedAnswer("truncated", None, note="hit max_tokens")
    if not content or not content.strip():
        return ParsedAnswer("invalid_json", None, note="empty content")
    obj = last_json_object(_FENCE_RE.sub("", content))
    if obj is None:
        return ParsedAnswer("invalid_json", None, note="no JSON object in content")
    if "answer" not in obj:
        return ParsedAnswer("invalid_json", None, note="JSON object has no 'answer' key")
    raw = obj["answer"]
    if isinstance(raw, dict | list) or raw is None:
        return ParsedAnswer("invalid_json", None, note=f"answer is {type(raw).__name__}")
    source_id = obj.get("source_id")
    quote = obj.get("quote")
    return ParsedAnswer(
        "ok",
        normalize_answer(raw, field),
        source_id=str(source_id) if source_id is not None else None,
        quote=quote if isinstance(quote, str) else None,
    )
