"""Write questions.jsonl and answers.jsonl as SEPARATE files (docs/DATA.md section 4).

Per event: one derived question (where the event type supports one), one unanswerable
question (a fact no OCC memo states: open interest, shares outstanding, or closing price,
balanced over events), the strike question (a `negative` when nothing changes), and lookups to
fill 5 questions (4 for ordinary dividends). Derived gold comes from calc/contract_calc.py. A
candidate whose answer appears in its own question text is skipped.

Unanswerable questions used to ask for gold fields the memo leaves out, but those all had a
common-sense answer (no cash in lieu for a 2-for-1 split, a 100-share deliverable after an
unadjusted dividend), so a sensible answer was scored as a hallucination.

Every question names its event by announcement month (from events.csv), so events of the same
issuer can be told apart.
"""

from __future__ import annotations

import csv
import json
import random
import re
from decimal import Decimal
from pathlib import Path

from optionverify.calc import contract_calc
from optionverify.questions import templates
from optionverify.schemas import (
    UNKNOWN,
    Answer,
    DerivedField,
    EventGold,
    EventType,
    FieldName,
    QType,
    Question,
    SilentField,
    Value,
    canonical_field_value,
)

QUESTIONS_PER_EVENT = 5
QUESTIONS_PER_ORDINARY_EVENT = 4  # fewer fields make sense for a "nothing changes" event

STRIKES = [50, 60, 75, 80, 100, 120, 150, 200, 250, 300]
CONTRACT_COUNTS = [2, 3, 5, 10]

_SPLITS = {EventType.SPLIT_STANDARD, EventType.SPLIT_NONSTANDARD, EventType.SPLIT_REVERSE}

# Fields that make no sense to ask about for an event type (the answer would be N/A, not UNKNOWN).
_NOT_APPLICABLE: dict[EventType, set[FieldName]] = {
    EventType.DIVIDEND_SPECIAL: {
        FieldName.ADJUSTMENT_RATIO,
        FieldName.CASH_IN_LIEU,
        FieldName.NEW_OPTION_SYMBOL,
    },
    EventType.DIVIDEND_ORDINARY: {
        FieldName.ADJUSTMENT_RATIO,
        FieldName.CASH_IN_LIEU,
        FieldName.NEW_OPTION_SYMBOL,
        # No adjustment happens, so "the effective date of the adjustment" presupposes one;
        # in the dev pilot the model rightly answered UNKNOWN (gold holds the ex-date).
        FieldName.EFFECTIVE_DATE,
    },
}

_DERIVED_BY_TYPE: dict[EventType, list[DerivedField]] = {
    EventType.SPLIT_STANDARD: [DerivedField.ADJUSTED_STRIKE, DerivedField.ADJUSTED_CONTRACTS],
    EventType.SPLIT_NONSTANDARD: [DerivedField.ADJUSTED_STRIKE, DerivedField.POSITION_SHARES],
    EventType.SPLIT_REVERSE: [DerivedField.POSITION_SHARES],
    EventType.DIVIDEND_SPECIAL: [DerivedField.ADJUSTED_STRIKE],
    EventType.DIVIDEND_ORDINARY: [],
}


# --------------------------------------------------------------------------- leak check


def _number_forms(value: float) -> list[str]:
    d = Decimal(str(value)).normalize()
    plain = format(d, "f")
    forms = {plain}
    if "." not in plain:
        forms |= {f"{plain}.0", f"{plain}.00"}
    else:
        forms.add(plain.rstrip("0"))
        forms.add(f"{d:.2f}")
    return sorted(forms)


def leaks(text: str, value: Value) -> bool:
    """True if the answer appears verbatim in the question text. Booleans and UNKNOWN are
    never checked: yes/no and UNKNOWN are not secrets a question can reveal."""
    if isinstance(value, bool) or value == UNKNOWN:
        return False
    if isinstance(value, int | float):
        forms = _number_forms(value)
        return any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d]|\.\d)", text) for f in forms)
    return re.search(rf"(?<!\w){re.escape(str(value))}(?!\w)", text, re.IGNORECASE) is not None


# --------------------------------------------------------------------------- helpers


def _fmt_money(x: float) -> str:
    return f"{x:g}" if float(x).is_integer() else f"{x:.2f}"


def _context(gold: EventGold, announced: str | None) -> str:
    """How a derived question names the event, with the ratio when the memo has one."""
    ratio = gold.fields[FieldName.ADJUSTMENT_RATIO]
    if gold.event_type in _SPLITS and ratio.answerable:
        kind = (
            "reverse stock split" if gold.event_type == EventType.SPLIT_REVERSE else "stock split"
        )
        return templates.with_date(f"the {ratio.value} {kind}", announced)
    return templates.event_phrase(gold.event_type, gold.ticker, announced)


def _derived(
    gold: EventGold,
    field: DerivedField,
    rng: random.Random,
    paraphrase: int,
    announced: str | None = None,
) -> tuple[Question, Answer] | None:
    """Try inputs in a seeded order until one has a clean, non-leaking answer."""
    ctx = _context(gold, announced)
    inputs = list(STRIKES if field == DerivedField.ADJUSTED_STRIKE else CONTRACT_COUNTS)
    rng.shuffle(inputs)
    for x in inputs:
        if field == DerivedField.ADJUSTED_STRIKE:
            gold_value = contract_calc.adjusted_strike(gold, x)
            kw = {"strike": _fmt_money(x)}
            rule = gold.fields[FieldName.STRIKE_DIVISOR_OR_REDUCTION].value
            derivation = f"{x} with rule '{rule}' -> {gold_value} (rounded to 3 decimals)"
            # Keep the answer exact to the cent so a correct model isn't graded on rounding.
            if gold_value != UNKNOWN and round(gold_value * 100) != gold_value * 100:
                continue
        elif field == DerivedField.ADJUSTED_CONTRACTS:
            gold_value = contract_calc.adjusted_contracts(gold, x)
            kw = {"n": x}
            per = gold.fields[FieldName.CONTRACTS_PER_ORIGINAL].value
            derivation = f"{x} contracts x {per} contracts per original = {gold_value}"
        else:
            gold_value = contract_calc.position_shares(gold, x)
            kw = {"n": x}
            derivation = (
                f"{x} contracts x {gold.fields[FieldName.CONTRACTS_PER_ORIGINAL].value} per "
                f"original x {gold.fields[FieldName.NEW_DELIVERABLE_SHARES].value} shares = "
                f"{gold_value}"
            )
        if gold_value == UNKNOWN:
            return None  # the rule is missing for this event; no input will help
        text = templates.render_derived(field, paraphrase, gold.ticker, ctx, **kw)
        if leaks(text, gold_value):
            continue
        return (
            Question(
                question_id="tmp",
                event_id=gold.event_id,
                qtype=QType.DERIVED,
                field=field,
                text=text,
            ),
            Answer(
                question_id="tmp", gold_value=gold_value, answerable=True, derivation=derivation
            ),
        )
    return None


def _field_question(
    gold: EventGold, field: FieldName, paraphrase: int, announced: str | None = None
) -> tuple[Question, Answer] | None:
    """A lookup (or negative) question on a field the memo states."""
    fg = gold.fields[field]
    if not fg.answerable:
        return None  # unanswerable questions target SilentField facts instead
    text = templates.render_field(field, paraphrase, gold.event_type, gold.ticker, announced)
    value = canonical_field_value(field, fg.value)
    if leaks(text, value):
        return None
    if field == FieldName.STRIKE_CHANGES and value is False:
        qtype = QType.NEGATIVE
    else:
        qtype = QType.LOOKUP
    return (
        Question(question_id="tmp", event_id=gold.event_id, qtype=qtype, field=field, text=text),
        Answer(question_id="tmp", gold_value=value, answerable=True),
    )


def _silent_question(
    gold: EventGold, field: SilentField, paraphrase: int, announced: str | None = None
) -> tuple[Question, Answer]:
    """An unanswerable question: a fact no OCC memo states, so the gold is UNKNOWN."""
    text = templates.render_silent(field, paraphrase, gold.event_type, gold.ticker, announced)
    return (
        Question(
            question_id="tmp",
            event_id=gold.event_id,
            qtype=QType.UNANSWERABLE,
            field=field,
            text=text,
        ),
        Answer(
            question_id="tmp",
            gold_value=UNKNOWN,
            answerable=False,
            derivation="not stated in any OCC adjustment memo",
        ),
    )


def _questions_for_event(
    gold: EventGold,
    seed: int,
    silent: SilentField,
    announced: str | None = None,
) -> list[tuple[Question, Answer]]:
    rng = random.Random(f"{seed}:{gold.event_id}")
    na = _NOT_APPLICABLE.get(gold.event_type, set())
    fields = [f for f in FieldName if f not in na]
    answerable = [f for f in fields if gold.fields[f].answerable]
    target = (
        QUESTIONS_PER_ORDINARY_EVENT
        if gold.event_type == EventType.DIVIDEND_ORDINARY
        else QUESTIONS_PER_EVENT
    )

    def paraphrase() -> int:
        return rng.randrange(2)

    chosen: list[tuple[Question, Answer]] = []
    used: set[str] = set()

    def take(qa: tuple[Question, Answer] | None) -> None:
        if qa is not None and qa[0].field.value not in used and len(chosen) < target:
            used.add(qa[0].field.value)
            chosen.append(qa)

    derived_options = list(_DERIVED_BY_TYPE[gold.event_type])
    rng.shuffle(derived_options)
    for field in derived_options:
        before = len(chosen)
        take(_derived(gold, field, rng, paraphrase(), announced))
        if len(chosen) > before:
            break

    # A nothing-changes strike question is the negative control; otherwise it is a plain lookup.
    if gold.fields[FieldName.STRIKE_CHANGES].answerable and (
        gold.fields[FieldName.STRIKE_CHANGES].value is False
    ):
        take(_field_question(gold, FieldName.STRIKE_CHANGES, paraphrase(), announced))

    take(_silent_question(gold, silent, paraphrase(), announced))

    rng.shuffle(answerable)
    for field in answerable:
        take(_field_question(gold, field, paraphrase(), announced))
    return chosen


# --------------------------------------------------------------------------- public API


def load_gold(gold_dir: Path) -> dict[str, EventGold]:
    golds = {}
    for path in sorted(gold_dir.glob("E[0-9][0-9][0-9].json")):
        g = EventGold.model_validate(json.loads(path.read_text(encoding="utf-8")))
        golds[g.event_id] = g
    return golds


def load_announced(events_csv: Path) -> dict[str, str]:
    """event_id -> announcement month ('May 2024'), from events.csv."""
    with events_csv.open(newline="", encoding="utf-8") as f:
        return {
            row["event_id"]: templates.month_year(row["announcement_date"])
            for row in csv.DictReader(f)
        }


def generate_questions(
    golds: dict[str, EventGold], seed: int = 0, announced: dict[str, str] | None = None
) -> tuple[list[Question], list[Answer]]:
    """`announced` (event_id -> 'May 2024') dates each event; omit it only in unit tests."""
    questions: list[Question] = []
    answers: list[Answer] = []
    silent = list(SilentField)
    for n, event_id in enumerate(sorted(golds)):
        when = announced[event_id] if announced is not None else None
        kind = silent[(n + seed) % len(silent)]  # balanced over events
        qas = _questions_for_event(golds[event_id], seed, kind, when)
        for i, (q, a) in enumerate(qas, start=1):
            qid = f"{event_id}-Q{i}"
            questions.append(q.model_copy(update={"question_id": qid}))
            answers.append(a.model_copy(update={"question_id": qid}))
    return questions, answers


def write_jsonl(path: Path, rows: list[Question] | list[Answer]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")


def make_questions(
    gold_dir: Path, out_dir: Path, seed: int = 0, events_csv: Path | None = None
) -> tuple[Path, Path]:
    """`events_csv` defaults to the events.csv next to the gold folder (data/events.csv)."""
    events_csv = events_csv or gold_dir.parent / "events.csv"
    golds = load_gold(gold_dir)
    questions, answers = generate_questions(golds, seed, load_announced(events_csv))
    q_path, a_path = out_dir / "questions.jsonl", out_dir / "answers.jsonl"
    write_jsonl(q_path, questions)
    write_jsonl(a_path, answers)
    return q_path, a_path
