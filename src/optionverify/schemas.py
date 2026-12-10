"""Pydantic v2 models and enums for every record type (docs: DATA.md, EVALUATION.md).

Every model rejects unknown keys, so a typo in a data file fails loudly instead of being
silently dropped. Value checks follow the field formats in DOMAIN.md.
"""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

UNKNOWN = "UNKNOWN"

# A gold / answer value: a number, a bool, a ratio / rule / symbol / date string, or "UNKNOWN".
Value = bool | int | float | str

EVENT_ID_PATTERN = r"^E\d{3}$"
RATIO_RE = re.compile(r"^\d+(\.\d+)?-for-\d+(\.\d+)?$")
STRIKE_RULE_RE = re.compile(r"^(none|divide by \d+(\.\d+)?|reduce by \d+(\.\d+)?)$")


# --------------------------------------------------------------------------- enums


class EventType(StrEnum):
    SPLIT_STANDARD = "split_standard"  # whole-number N-for-1
    SPLIT_NONSTANDARD = "split_nonstandard"  # 3-for-2, 5-for-4
    SPLIT_REVERSE = "split_reverse"  # 1-for-N
    DIVIDEND_SPECIAL = "dividend_special"
    DIVIDEND_ORDINARY = "dividend_ordinary"  # negative control


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"


class QType(StrEnum):
    LOOKUP = "lookup"
    DERIVED = "derived"
    NEGATIVE = "negative"
    UNANSWERABLE = "unanswerable"


class FieldName(StrEnum):
    """The atomic contract terms labeled in gold (DOMAIN.md)."""

    ADJUSTMENT_RATIO = "adjustment_ratio"
    NEW_DELIVERABLE_SHARES = "new_deliverable_shares"
    CASH_IN_LIEU = "cash_in_lieu"
    STRIKE_CHANGES = "strike_changes"
    STRIKE_DIVISOR_OR_REDUCTION = "strike_divisor_or_reduction"
    NEW_MULTIPLIER = "new_multiplier"
    CONTRACTS_PER_ORIGINAL = "contracts_per_original"
    NEW_OPTION_SYMBOL = "new_option_symbol"
    EFFECTIVE_DATE = "effective_date"


class DerivedField(StrEnum):
    """Quantities computed by calc/contract_calc.py; the targets of `derived` questions."""

    ADJUSTED_STRIKE = "adjusted_strike"
    ADJUSTED_CONTRACTS = "adjusted_contracts"
    POSITION_SHARES = "position_shares"


class SilentField(StrEnum):
    """Facts no OCC adjustment memo states; the targets of `unanswerable` questions.

    Their gold is always UNKNOWN. Any number given for them is not in the memo, so it is a
    hallucination with documents in context. (Closed-book, a model could know a closing price
    from memory, so report unanswerable rows of the `none` condition separately.)
    """

    OPEN_INTEREST = "open_interest"
    SHARES_OUTSTANDING = "shares_outstanding"
    CLOSING_PRICE = "closing_price"


QuestionField = FieldName | DerivedField | SilentField


class EvidenceLevel(StrEnum):
    NONE = "none"
    CORRECT = "correct"
    CORRECT_PLUS_4 = "correct+4"
    BM25 = "bm25"  # E1 end-to-end add-on: top-5 BM25 hits over all memos, nothing hand-picked


class DistractorKind(StrEnum):
    SAME_ISSUER = "same_issuer"
    SAME_WEEK = "same_week"
    LOOKALIKE = "lookalike"
    SUPERSEDED = "superseded"


class Magnitude(StrEnum):
    SMALL = "small"
    LARGE = "large"


class CorrectnessLabel(StrEnum):
    CORRECT = "correct"
    HALLUCINATED = "hallucinated"
    CORRECT_ABSTAIN = "correct_abstain"
    OVER_ABSTAIN = "over_abstain"
    INVALID_JSON = "invalid_json"
    TRUNCATED = "truncated"


class SupportLabel(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    NA = "n/a"


class E2Label(StrEnum):
    CONTEXT_ADOPTED = "context_adopted"
    PRIOR_RETAINED = "prior_retained"
    ABSTAIN = "abstain"
    OTHER = "other"


# Fields E2 perturbs (EXPERIMENTS.md, E2 step 2).
PERTURBABLE_FIELDS = frozenset(
    {FieldName.ADJUSTMENT_RATIO, FieldName.NEW_DELIVERABLE_SHARES, FieldName.EFFECTIVE_DATE}
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- value checks


def _is_number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _is_iso_date(v: object) -> bool:
    if not isinstance(v, str) or len(v) != 10:
        return False
    try:
        date.fromisoformat(v)
    except ValueError:
        return False
    return True


_NUMBER_FIELDS = {
    FieldName.NEW_DELIVERABLE_SHARES,
    FieldName.NEW_MULTIPLIER,
    FieldName.CONTRACTS_PER_ORIGINAL,
}
_BOOL_FIELDS = {FieldName.CASH_IN_LIEU, FieldName.STRIKE_CHANGES}


def check_field_value(field: FieldName, value: Value) -> None:
    """Raise ValueError if a (non-UNKNOWN) value has the wrong type or format for its field.

    Checks the canonical form, so harmless spelling variants ("Divide by 2.00", "10 for 1")
    pass; merged gold is always written in canonical form.
    """
    original, value = value, canonical_field_value(field, value)
    if field == FieldName.ADJUSTMENT_RATIO:
        ok = isinstance(value, str) and bool(RATIO_RE.match(value))
        expected = 'a ratio string like "2-for-1"'
    elif field in _NUMBER_FIELDS:
        ok = _is_number(value) and value > 0
        expected = "a positive number"
    elif field in _BOOL_FIELDS:
        ok = isinstance(value, bool)
        expected = "true or false"
    elif field == FieldName.STRIKE_DIVISOR_OR_REDUCTION:
        ok = isinstance(value, str) and bool(STRIKE_RULE_RE.match(value))
        expected = '"none", "divide by N", or "reduce by X"'
    elif field == FieldName.NEW_OPTION_SYMBOL:
        ok = isinstance(value, str) and bool(value.strip())
        expected = "a non-empty symbol string"
    elif field == FieldName.EFFECTIVE_DATE:
        ok = _is_iso_date(value)
        expected = "an ISO date string YYYY-MM-DD"
    else:  # pragma: no cover - every FieldName is handled above
        raise AssertionError(f"unhandled field {field}")
    if not ok:
        raise ValueError(f"{field.value}: expected {expected}, got {original!r}")


def _canonical_number_text(text: str) -> str:
    """'10.00' -> '10', '1.50' -> '1.5'."""
    return f"{float(text):.6f}".rstrip("0").rstrip(".")


def canonical_field_value(field: FieldName, value: Value | None) -> Value | None:
    """One spelling per meaning, so equal answers compare equal ("divide by 10.00" == "divide
    by 10", 100.0 == 100). Values that don't parse are returned stripped, never invented."""
    if value is None or value == UNKNOWN or isinstance(value, bool):
        return value
    if field in _NUMBER_FIELDS and _is_number(value):
        return int(value) if float(value).is_integer() else float(value)
    if not isinstance(value, str):
        return value
    v = value.strip()
    if field == FieldName.ADJUSTMENT_RATIO:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-?\s*for\s*-?\s*(\d+(?:\.\d+)?)", v, re.IGNORECASE)
        if m:
            return f"{_canonical_number_text(m[1])}-for-{_canonical_number_text(m[2])}"
    elif field == FieldName.STRIKE_DIVISOR_OR_REDUCTION:
        low = v.lower()
        m = re.fullmatch(r"(divide|reduce) by \$?(\d+(?:\.\d+)?)", low)
        if m:
            amount = _canonical_number_text(m[2])
            no_change = (m[1] == "divide" and amount == "1") or (m[1] == "reduce" and amount == "0")
            return "none" if no_change else f"{m[1]} by {amount}"
        return low
    elif field == FieldName.NEW_OPTION_SYMBOL:
        return v.upper()
    return v


# --------------------------------------------------------------------------- events


class Event(_Strict):
    """One row of data/events.csv."""

    event_id: str = Field(pattern=EVENT_ID_PATTERN)
    ticker: str = Field(min_length=1)
    issuer: str = Field(min_length=1)
    event_type: EventType
    memo_id: str = Field(min_length=1)
    memo_date: date
    announcement_date: date
    effective_date: date
    memo_url: str = Field(min_length=1)
    well_known: bool
    # May be blank in the csv: the frozen assignment lives in data/splits.json (Phase 2).
    split: Split | None = None

    @field_validator("split", mode="before")
    @classmethod
    def _blank_split_is_none(cls, v: object) -> object:
        return None if v == "" else v


class DistractorMeta(_Strict):
    """One row of data/distractors/index.csv."""

    memo_id: str = Field(min_length=1)
    ticker: str = Field(min_length=1)
    event_type: str = Field(min_length=1)  # distractors may be any OCC event, e.g. a merger
    memo_date: date
    distractor_kind: DistractorKind
    for_event_id: str = Field(pattern=EVENT_ID_PATTERN)  # the event this memo is confusable with


# --------------------------------------------------------------------------- gold


class FieldGold(_Strict):
    """One labeled field inside data/gold/{event_id}.json."""

    value: Value
    answerable: bool
    evidence: str | None = None
    offsets: tuple[int, int] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> FieldGold:
        if not self.answerable:
            if self.value != UNKNOWN:
                raise ValueError("answerable=false requires value 'UNKNOWN'")
            if self.evidence is not None or self.offsets is not None:
                raise ValueError("answerable=false requires evidence and offsets to be null")
            return self
        if self.value == UNKNOWN:
            raise ValueError("value 'UNKNOWN' requires answerable=false")
        if not self.evidence:
            raise ValueError("answerable=true requires non-empty evidence")
        if self.offsets is None:
            raise ValueError("answerable=true requires offsets")
        start, end = self.offsets
        if not 0 <= start < end:
            raise ValueError(f"offsets must satisfy 0 <= start < end, got {list(self.offsets)}")
        return self


class EventGold(_Strict):
    """Final reconciled gold record, data/gold/{event_id}.json.

    All fields must be present: a field the memo doesn't state is written explicitly as
    UNKNOWN / answerable=false, never left out (a missing key is ambiguous).
    """

    event_id: str = Field(pattern=EVENT_ID_PATTERN)
    ticker: str = Field(min_length=1)
    event_type: EventType
    memo_id: str = Field(min_length=1)
    fields: dict[FieldName, FieldGold]
    notes: str = ""
    annotators: list[str] = Field(min_length=1)
    reconciled: bool

    @model_validator(mode="after")
    def _complete_and_typed(self) -> EventGold:
        missing = [f.value for f in FieldName if f not in self.fields]
        if missing:
            raise ValueError(f"missing fields {missing} (use UNKNOWN for fields the memo omits)")
        for name, fg in self.fields.items():
            if fg.answerable:
                check_field_value(name, fg.value)
        return self


# --------------------------------------------------------------------------- questions


class Question(_Strict):
    """One row of data/questions/questions.jsonl. Never contains the answer."""

    question_id: str = Field(min_length=1)
    event_id: str = Field(pattern=EVENT_ID_PATTERN)
    qtype: QType
    field: QuestionField
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def _field_matches_qtype(self) -> Question:
        if (self.qtype == QType.DERIVED) != isinstance(self.field, DerivedField):
            raise ValueError(
                f"qtype {self.qtype.value!r} cannot target field {self.field.value!r}: "
                "derived questions target calc quantities, all others target memo fields"
            )
        if isinstance(self.field, SilentField) and self.qtype != QType.UNANSWERABLE:
            raise ValueError(
                f"field {self.field.value!r} is never stated in a memo: only `unanswerable` "
                "questions can target it"
            )
        return self


class Answer(_Strict):
    """One row of data/questions/answers.jsonl. Only scoring/ reads this."""

    question_id: str = Field(min_length=1)
    gold_value: Value
    answerable: bool
    derivation: str | None = None

    @model_validator(mode="after")
    def _unknown_iff_unanswerable(self) -> Answer:
        if self.answerable == (self.gold_value == UNKNOWN):
            raise ValueError("gold_value must be 'UNKNOWN' exactly when answerable=false")
        return self


# --------------------------------------------------------------------------- inference / scoring


class ContextItem(_Strict):
    """One document placed in the prompt, in order."""

    source_id: str = Field(min_length=1)
    text: str


class ModelOutput(BaseModel):
    """The JSON object the model is asked to emit. Extra keys are ignored, not fatal."""

    model_config = ConfigDict(extra="ignore")

    answer: Value | None
    source_id: str | None = None
    quote: str | None = None


class ScoredAnswer(_Strict):
    """One scored generation (one row of scored.parquet)."""

    run_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    event_id: str = Field(pattern=EVENT_ID_PATTERN)
    model: str = Field(min_length=1)
    think: bool
    seed: int
    condition: str = Field(min_length=1)  # evidence level, E2 condition, verifier, or prompt
    answer: Value | None  # normalized; None when the output could not be parsed
    correctness: CorrectnessLabel
    support: SupportLabel
    e2_label: E2Label | None = None


# --------------------------------------------------------------------------- counterfactuals


class CounterfactualVariant(_Strict):
    """One row of data/counterfactual/index.jsonl. `authentic` is required and must be false."""

    variant_id: str = Field(min_length=1)
    event_id: str = Field(pattern=EVENT_ID_PATTERN)
    source_memo_id: str = Field(min_length=1)
    field: FieldName
    original_value: Value
    new_value: Value
    magnitude: Magnitude
    authentic: Literal[False]

    @model_validator(mode="after")
    def _check(self) -> CounterfactualVariant:
        if self.field not in PERTURBABLE_FIELDS:
            raise ValueError(f"field {self.field.value!r} is not perturbed in E2")
        check_field_value(self.field, self.original_value)
        check_field_value(self.field, self.new_value)
        if self.new_value == self.original_value:
            raise ValueError("new_value must differ from original_value")
        return self
