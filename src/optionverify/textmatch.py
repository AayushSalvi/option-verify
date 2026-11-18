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

from optionverify.memo_fields import (
    expected_derived,
    extract_fields,
    states_no_cash_in_lieu,
)
from optionverify.memo_fields import (
    infer_field as infer_question_field,
)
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


def _bool_in_quote(field: QuestionField | None, value: bool, quote: str) -> bool:
    """A yes/no answer is supported only if the quote states the fact it answers: a strike
    rule (changes iff the rule is not 'none'), or cash in lieu (present / explicitly absent).
    Without a known field there is nothing to check a bare yes/no against, so it is unsupported."""
    if field == FieldName.STRIKE_CHANGES:
        rule = extract_fields(quote).get(FieldName.STRIKE_DIVISOR_OR_REDUCTION)
        return rule is not None and (rule != "none") == value
    if field == FieldName.CASH_IN_LIEU:
        if value:
            return extract_fields(quote).get(FieldName.CASH_IN_LIEU) is True
        return states_no_cash_in_lieu(quote)
    return False


def value_in_quote(field: QuestionField | None, value: Value, quote: str) -> bool:
    """Does the quote contain the answer, allowing for harmless spelling differences?
    A 'none' strike rule has no number to find, so it is accepted on the quote alone (the
    fuzzy match has already shown the quote is real)."""
    if isinstance(value, bool):
        return _bool_in_quote(field, value, quote)
    if isinstance(value, int | float):
        if any(abs(n - value) <= 0.001 for n in _numbers(quote)):
            return True
        # Some quotes state a number by implication ("WILL NOT BE ADJUSTED" means one contract
        # per original); the typed extractor knows those wordings.
        stated = extract_fields(quote).get(field) if isinstance(field, FieldName) else None
        return isinstance(stated, int | float) and abs(stated - value) <= 0.001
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


# Memo facts a derived answer depends on. A quote supports a derived answer only if it states
# at least one of them and the answer follows from the cited memo.
_REQUIRED_FACTS: dict[DerivedField, tuple[FieldName, ...]] = {
    DerivedField.ADJUSTED_STRIKE: (FieldName.STRIKE_DIVISOR_OR_REDUCTION,),
    DerivedField.ADJUSTED_CONTRACTS: (FieldName.CONTRACTS_PER_ORIGINAL,),
    DerivedField.POSITION_SHARES: (
        FieldName.CONTRACTS_PER_ORIGINAL,
        FieldName.NEW_DELIVERABLE_SHARES,
    ),
}


def _derived_supported(
    field: DerivedField, value: Value, doc_text: str, quote: str, question: str | None
) -> bool:
    """A derived value (new strike, contracts, position size) never appears in a memo, so the
    quote must state the rule it follows from, and the value must be what that rule gives.

    1. the quote states a fact the computation depends on (a header line does not); and
    2. if the question's inputs are known, recomputing from the cited memo gives the answer.
    Without the question only (1) can be checked."""
    stated = extract_fields(quote)
    if not any(f in stated.values for f in _REQUIRED_FACTS[field]):
        return False
    if question is None:
        return True
    expected, _ = expected_derived(field, extract_fields(doc_text), question)
    return (
        isinstance(expected, int | float)
        and isinstance(value, int | float)
        and not isinstance(value, bool)
        and abs(expected - value) <= 0.001
    )


def is_supported(
    field: QuestionField | None,
    value: Value,
    source_id: str | None,
    quote: str | None,
    context: list[ContextItem],
    threshold: float = THRESHOLD,
    question: str | None = None,
) -> bool:
    """Full support check: the cited source was in context, the quote is really in it, and the
    quote backs the answer. Pass `question` for derived answers (it supplies the inputs to
    recompute) and to infer the field when it is not given."""
    if not source_id or not quote:
        return False
    doc = next((d for d in context if d.source_id == source_id), None)
    if doc is None or not quote_in_document(quote, doc.text, threshold):
        return False
    if field is None and question is not None:
        field = infer_question_field(question)
    if isinstance(field, DerivedField):
        return _derived_supported(field, value, doc.text, quote, question)
    return value_in_quote(field, value, quote)
