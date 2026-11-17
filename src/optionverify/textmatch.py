"""Quote and value matching against documents, with rapidfuzz (docs/EVALUATION.md section 2).

supported = the cited source_id was in context AND the quote (at least MIN_QUOTE_CHARS long)
fuzzy-matches inside that document (>= 90) AND the answer value appears in the quote.

Pure text matching over the documents shown to the model: no labels, no answer key. That is
why scoring/ (the support label), verify/ (V1) and agent/ can all import it. When the field
is unknown (a verifier or agent sees only free text), the field is inferred from the value.
"""

from __future__ import annotations

import re

from dateutil import parser as dateparser
from rapidfuzz import fuzz

from optionverify.schemas import ContextItem, DerivedField, FieldName, QuestionField, Value

THRESHOLD = 90.0
# A quote must be long enough to be evidence. A bare value ("2", "100") fuzzy-matches almost
# any memo, so it would make "supported" meaningless. 12 characters still admits short real
# statements such as "Strike Divisor: 2" or "New Multiplier: 100".
MIN_QUOTE_CHARS = 12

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
    if len(q) < MIN_QUOTE_CHARS:
        return False
    return fuzz.partial_ratio(q, _norm(document)) >= threshold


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


_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RULE_VALUE_RE = re.compile(r"^(divide|reduce) by \d+(\.\d+)?$|^none$")
_RATIO_VALUE_RE = re.compile(r"^\d+(\.\d+)?-for-\d+(\.\d+)?$")


def infer_field(value: Value) -> FieldName | None:
    """Best-effort field from the shape of a normalized value (None: plain text/number)."""
    if not isinstance(value, str):
        return None
    if _RATIO_VALUE_RE.match(value):
        return FieldName.ADJUSTMENT_RATIO
    if _ISO_RE.match(value):
        return FieldName.EFFECTIVE_DATE
    if _RULE_VALUE_RE.match(value):
        return FieldName.STRIKE_DIVISOR_OR_REDUCTION
    return None


def value_in_quote(field: QuestionField | None, value: Value, quote: str) -> bool:
    """Does the quote contain the answer, allowing for harmless spelling differences?
    Booleans and 'none' rules are statements about absence of change, so there is nothing
    to find textually; those are checked by the fuzzy match alone."""
    if isinstance(value, bool):
        return True
    if isinstance(value, int | float):
        return any(abs(n - value) <= 0.001 for n in _numbers(quote))
    text = str(value)
    field = field or infer_field(value)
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
        m = re.fullmatch(r"(?:divide|reduce) by (\d+(?:\.\d+)?)", text)
        if not m:  # the model answered with something that isn't a rule: look for it verbatim
            return _norm(text) in _norm(quote)
        return any(abs(n - float(m[1])) <= 0.001 for n in _numbers(quote))
    return _norm(text) in _norm(quote)


def is_supported(
    field: QuestionField | None,
    value: Value,
    source_id: str | None,
    quote: str | None,
    context: list[ContextItem],
    threshold: float = THRESHOLD,
) -> bool:
    """Full support check. Derived answers (a computed strike, say) are never printed in a
    memo, so for them the quote only has to support the rule: the value check is skipped."""
    if not source_id or not quote:
        return False
    doc = next((d for d in context if d.source_id == source_id), None)
    if doc is None or not quote_in_document(quote, doc.text, threshold):
        return False
    if isinstance(field, DerivedField):
        return True
    return value_in_quote(field, value, quote)
