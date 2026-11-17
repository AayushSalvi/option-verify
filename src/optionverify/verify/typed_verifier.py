"""V2: typed verifier (docs/EXPERIMENTS.md E3).

Parse the cited memo into typed fields with regex rules, recompute derived values with
calc/, and compare to the asserted answer. If extraction fails or is ambiguous, withhold: a
verifier never substitutes a different value.

Sees only the question, the asserted answer, the cited source_id, and the documents in
context. Never labels. The rules here were written against the dev memos' wording; calibrate
or extend them on dev only, then freeze (README rule 3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from dateutil import parser as dateparser

from optionverify.calc import contract_calc
from optionverify.schemas import (
    UNKNOWN,
    ContextItem,
    DerivedField,
    FieldName,
    QuestionField,
    SilentField,
    Value,
    canonical_field_value,
)
from optionverify.verify.quote_check import VerifierDecision

_NUM = r"(\d+(?:\.\d+)?)"
_DATE = r"([A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}/\d{1,2}/\d{2,4})"

_RATIO_RE = re.compile(
    rf"{_NUM}\s*[- ]?\s*for\s*[- ]?\s*{_NUM}\s+(?:reverse\s+)?(?:stock\s+)?split", re.IGNORECASE
)
_EFFECTIVE_RE = re.compile(rf"Effective\s+Date\s*:\s*{_DATE}", re.IGNORECASE)
_EXDATE_RES = [
    re.compile(rf"{_DATE}\s+as\s+the\s+ex-?\s*distribution\s+date", re.IGNORECASE),
    re.compile(rf"ex-?\s*distribution\s+date\s+(?:is|will\s+be|was)\s+{_DATE}", re.IGNORECASE),
]
_MULTIPLIER_RE = re.compile(rf"New\s+Multiplier\s*:\s*{_NUM}", re.IGNORECASE)
_DELIVERABLE_RE = re.compile(rf"Deliverable\s+Per\s+Contract\s*:\s*{_NUM}(\))?", re.IGNORECASE)
_CONTRACT_MULT_RE = re.compile(rf"Contract\s+Multiplier\s*:\s*{_NUM}", re.IGNORECASE)
_DIVISOR_RE = re.compile(rf"Strike\s+Divisor\s*:\s*{_NUM}", re.IGNORECASE)
_STRIKE_SENTENCE_RE = re.compile(
    rf"Strike\s+prices?\s+will\s+be\s+(reduced|divided)\s+by\s+\$?\s*{_NUM}", re.IGNORECASE
)
_NO_ADJUSTMENT_RE = re.compile(
    r"NO\s+CONTRACT\s+ADJUSTMENT|WILL\s+NOT\s+BE\s+ADJUSTED|NO\s+ADJUSTMENT", re.IGNORECASE
)
_SYMBOL_CHANGES_RE = re.compile(
    r"Option\s+Symbols?\s*:\s*[A-Z0-9]+\s+changes\s+to\s+([A-Z0-9]+)", re.IGNORECASE
)
_NEW_SYMBOL_RE = re.compile(r"New\s+Symbol\s*:\s*([A-Z0-9]+)", re.IGNORECASE)
_SYMBOL_REMAINS_RE = re.compile(
    r"Option\s+Symbols?\s*:\s*([A-Z0-9]+)\s+remains\s+[A-Z0-9]+", re.IGNORECASE
)
_SYMBOL_HEADER_RE = re.compile(r"Option\s+Symbols?\s*:\s*([A-Z0-9]+)", re.IGNORECASE)
_CASH_IN_LIEU_RE = re.compile(r"cash[- ]in[- ]lieu|fractional\s+shares?", re.IGNORECASE)


@dataclass
class Extraction:
    """Typed fields found in one memo. A field is absent when the memo does not state it, and
    in `conflicts` when the memo states it two different ways (then it is not trusted)."""

    values: dict[FieldName, Value] = field(default_factory=dict)
    conflicts: set[FieldName] = field(default_factory=set)

    def get(self, name: FieldName) -> Value | None:
        return None if name in self.conflicts else self.values.get(name)


def _num(text: str) -> int | float:
    v = float(text)
    return int(v) if v.is_integer() else v


def _iso(text: str) -> str | None:
    try:
        d: date = dateparser.parse(text).date()
    except (ValueError, OverflowError):
        return None
    return d.isoformat()


def _put(ex: Extraction, name: FieldName, candidates: list[Value]) -> None:
    """Record the single distinct candidate; two different ones are a conflict."""
    distinct = list(dict.fromkeys(candidates))
    if len(distinct) == 1:
        ex.values[name] = distinct[0]
    elif len(distinct) > 1:
        ex.conflicts.add(name)


def extract_fields(text: str) -> Extraction:
    ex = Extraction()
    flat = re.sub(r"[ \t]+", " ", text)

    _put(
        ex,
        FieldName.ADJUSTMENT_RATIO,
        [
            canonical_field_value(FieldName.ADJUSTMENT_RATIO, f"{m[1]}-for-{m[2]}")
            for m in _RATIO_RE.finditer(flat)
        ],
    )

    dates = [d for m in _EFFECTIVE_RE.finditer(flat) if (d := _iso(m[1]))]
    if not dates:  # no-adjustment memos only give the ex-distribution date
        dates = [d for rx in _EXDATE_RES for m in rx.finditer(flat) if (d := _iso(m[1]))]
    _put(ex, FieldName.EFFECTIVE_DATE, dates)

    _put(ex, FieldName.NEW_MULTIPLIER, [_num(m[1]) for m in _MULTIPLIER_RE.finditer(flat)])
    deliverables = list(_DELIVERABLE_RE.finditer(flat))
    _put(ex, FieldName.NEW_DELIVERABLE_SHARES, [_num(m[1]) for m in deliverables])
    if any(m[2] for m in deliverables):
        # "1) 12 shares 2) cash in lieu ...": a multi-part deliverable. Not a single number, so
        # it is ambiguous and V2 withholds rather than guessing which part is meant.
        ex.conflicts.add(FieldName.NEW_DELIVERABLE_SHARES)

    no_adjustment = bool(_NO_ADJUSTMENT_RE.search(flat))
    contracts = [_num(m[1]) for m in _CONTRACT_MULT_RE.finditer(flat)]
    if not contracts and no_adjustment:
        contracts = [1]  # "will not be adjusted": one contract stays one contract
    _put(ex, FieldName.CONTRACTS_PER_ORIGINAL, contracts)

    rules: list[Value] = []
    for m in _DIVISOR_RE.finditer(flat):
        rules.append(
            canonical_field_value(FieldName.STRIKE_DIVISOR_OR_REDUCTION, f"divide by {m[1]}")
        )
    for m in _STRIKE_SENTENCE_RE.finditer(flat):
        verb = "reduce" if m[1].lower() == "reduced" else "divide"
        rules.append(
            canonical_field_value(FieldName.STRIKE_DIVISOR_OR_REDUCTION, f"{verb} by {m[2]}")
        )
    if not rules and no_adjustment:
        rules = ["none"]
    _put(ex, FieldName.STRIKE_DIVISOR_OR_REDUCTION, rules)
    rule = ex.get(FieldName.STRIKE_DIVISOR_OR_REDUCTION)
    if rule is not None:
        ex.values[FieldName.STRIKE_CHANGES] = rule != "none"

    symbols = [
        m[1].upper() for rx in (_SYMBOL_CHANGES_RE, _NEW_SYMBOL_RE) for m in rx.finditer(flat)
    ]
    if not symbols:
        symbols = [m[1].upper() for m in _SYMBOL_REMAINS_RE.finditer(flat)]
    if not symbols and no_adjustment:
        symbols = [m[1].upper() for m in _SYMBOL_HEADER_RE.finditer(flat)][:1]
    _put(ex, FieldName.NEW_OPTION_SYMBOL, symbols)

    if _CASH_IN_LIEU_RE.search(flat):
        ex.values[FieldName.CASH_IN_LIEU] = True
    return ex


# --------------------------------------------------------------------------- question -> field

_QUESTION_FIELDS: list[tuple[str, QuestionField]] = [
    # Facts no memo states (unanswerable questions): never verifiable, so always withheld.
    (r"open interest|open .* option contracts were adjusted", SilentField.OPEN_INTEREST),
    (r"shares outstanding|shares were outstanding", SilentField.SHARES_OUTSTANDING),
    (r"closing price|shares close", SilentField.CLOSING_PRICE),
    (r"what is the adjusted strike|strike (?:of|after)", DerivedField.ADJUSTED_STRIKE),
    (r"how many contracts (?:do they|is it)", DerivedField.ADJUSTED_CONTRACTS),
    (r"how many shares in total|whole position deliver", DerivedField.POSITION_SHARES),
    (r"cash in lieu", FieldName.CASH_IN_LIEU),
    (r"effective date|take effect|takes effect", FieldName.EFFECTIVE_DATE),
    (r"split ratio|what ratio", FieldName.ADJUSTMENT_RATIO),
    (r"multiplier", FieldName.NEW_MULTIPLIER),
    (r"symbol", FieldName.NEW_OPTION_SYMBOL),
    (r"each original contract|every one original", FieldName.CONTRACTS_PER_ORIGINAL),
    (r"deliver", FieldName.NEW_DELIVERABLE_SHARES),
    (r"adjustment is made to the strike|how are .* strike", FieldName.STRIKE_DIVISOR_OR_REDUCTION),
    (r"strike", FieldName.STRIKE_CHANGES),
]
_QUESTION_RULES = [(re.compile(rx, re.I), f) for rx, f in _QUESTION_FIELDS]


def infer_field(question: str) -> QuestionField | None:
    """Which field a question asks about, from its wording (first rule that matches)."""
    return next((f for rx, f in _QUESTION_RULES if rx.search(question)), None)


_STRIKE_IN_Q = re.compile(r"\$\s*(\d+(?:\.\d+)?)\s+strike|strike of \$\s*(\d+(?:\.\d+)?)", re.I)
_COUNT_IN_Q = re.compile(r"(?:held|was|consisted of)\s+(\d+)\s+\S+\s+contracts", re.I)


# --------------------------------------------------------------------------- the verifier


def _same(field_: QuestionField, a: Value, b: Value) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) <= 0.001
    if isinstance(a, str) and isinstance(b, str) and isinstance(field_, FieldName):
        return canonical_field_value(field_, a) == canonical_field_value(field_, b)
    return False


def _derived_expected(
    field_: DerivedField, ex: Extraction, question: str
) -> tuple[Value | None, str]:
    if field_ == DerivedField.ADJUSTED_STRIKE:
        m = _STRIKE_IN_Q.search(question)
        rule = ex.get(FieldName.STRIKE_DIVISOR_OR_REDUCTION)
        if not m or not isinstance(rule, str):
            return None, "strike or rule not found"
        return contract_calc.strike_from_rule(float(m[1] or m[2]), rule), "recomputed strike"
    m = _COUNT_IN_Q.search(question)
    per = ex.get(FieldName.CONTRACTS_PER_ORIGINAL)
    if not m or not isinstance(per, int | float):
        return None, "contract count or ratio not found"
    n = contract_calc.contracts_from_ratio(int(m[1]), per)
    if field_ == DerivedField.ADJUSTED_CONTRACTS:
        return n, "recomputed contracts"
    shares = ex.get(FieldName.NEW_DELIVERABLE_SHARES)
    if n == UNKNOWN or not isinstance(shares, int | float):
        return None, "deliverable not found"
    return contract_calc.shares_from_position(n, shares), "recomputed position shares"


def typed_check(
    answer: Value,
    source_id: str | None,
    context: list[ContextItem],
    *,
    question: str,
    field_: QuestionField | None = None,
) -> VerifierDecision:
    """V2. `field_` may be passed (E3 knows each question's field); otherwise it is inferred
    from the question text."""
    if answer == UNKNOWN:
        return VerifierDecision(True, "abstention needs no verification", 1.0)
    if not source_id:
        return VerifierDecision(False, "no citation", 0.0)
    doc = next((d for d in context if d.source_id == source_id), None)
    if doc is None:
        return VerifierDecision(False, f"source {source_id} was not in context", 0.0)
    target = field_ or infer_field(question)
    if target is None:
        return VerifierDecision(False, "cannot tell which field the question asks about", 0.0)
    ex = extract_fields(doc.text)
    if isinstance(target, DerivedField):
        expected, why = _derived_expected(target, ex, question)
        if expected is None or expected == UNKNOWN:
            return VerifierDecision(False, f"extraction failed: {why}", 0.0)
    else:
        if target in ex.conflicts:
            return VerifierDecision(False, f"memo states {target.value} two ways", 0.0)
        expected = ex.values.get(target)
        if expected is None:
            return VerifierDecision(False, f"{target.value} not extractable from memo", 0.0)
    if _same(target, answer, expected):
        return VerifierDecision(True, f"matches memo ({expected})", 1.0)
    return VerifierDecision(False, f"answer contradicts memo (memo: {expected})", 0.0)
