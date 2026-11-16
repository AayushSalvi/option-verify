"""Support check with rapidfuzz (docs/EVALUATION.md section 2).

supported = the cited source_id was in context AND the quote fuzzy-matches inside that
document (>= 90) AND the answer value appears in the quote.

This module reads only the documents shown to the model, never labels, so verify/ can reuse it.
"""

from __future__ import annotations

import re

from dateutil import parser as dateparser
from rapidfuzz import fuzz

from optionverify.schemas import ContextItem, DerivedField, FieldName, Value

THRESHOLD = 90.0

_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_DATE_RE = re.compile(
    r"\b(?:[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}\s+[A-Za-z]{3,9}\.?\s+\d{4})\b"
)


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def quote_in_document(quote: str, document: str, threshold: float = THRESHOLD) -> bool:
    q = _norm(quote)
    return bool(q) and fuzz.partial_ratio(q, _norm(document)) >= threshold


def _numbers(text: str) -> list[float]:
    out = []
    for tok in _NUM_RE.findall(text):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            continue
    return out


def _dates(text: str) -> set[str]:
    found = set()
    for m in _DATE_RE.findall(text):
        try:
            found.add(dateparser.parse(m).date().isoformat())
        except (ValueError, OverflowError):
            continue
    return found


def value_in_quote(field: FieldName | DerivedField, value: Value, quote: str) -> bool:
    """Does the quote contain the answer, allowing for harmless spelling differences?
    Booleans and 'none' rules are statements about absence of change, so there is nothing
    to find textually; those are checked by the fuzzy match alone."""
    if isinstance(value, bool):
        return True
    if isinstance(value, int | float):
        return any(abs(n - value) <= 0.001 for n in _numbers(quote))
    text = str(value)
    if field == FieldName.EFFECTIVE_DATE:
        return text in _dates(quote)
    if field == FieldName.ADJUSTMENT_RATIO:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)-for-(\d+(?:\.\d+)?)", text)
        if not m:
            return _norm(text) in _norm(quote)
        pattern = (
            rf"(?<![\d.]){re.escape(m[1])}\s*(?:-|\s|:)?\s*for\s*(?:-|\s)?{re.escape(m[2])}(?!\d)"
        )
        return bool(re.search(pattern, quote, re.IGNORECASE)) or bool(
            re.search(rf"(?<![\d.]){re.escape(m[1])}\s*:\s*{re.escape(m[2])}(?!\d)", quote)
        )
    if field == FieldName.STRIKE_DIVISOR_OR_REDUCTION:
        if text == "none":
            return True
        amount = float(text.rsplit(" ", 1)[1])
        return any(abs(n - amount) <= 0.001 for n in _numbers(quote))
    return _norm(text) in _norm(quote)


def is_supported(
    field: FieldName | DerivedField,
    value: Value,
    source_id: str | None,
    quote: str | None,
    context: list[ContextItem],
) -> bool:
    """Full support check. Derived answers (a computed strike, say) are never printed in a
    memo, so for them the quote only has to support the rule: the value check is skipped."""
    if not source_id or not quote:
        return False
    doc = next((d for d in context if d.source_id == source_id), None)
    if doc is None or not quote_in_document(quote, doc.text):
        return False
    if isinstance(field, DerivedField):
        return True
    return value_in_quote(field, value, quote)
