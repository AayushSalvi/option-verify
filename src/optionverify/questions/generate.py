"""Write questions.jsonl and answers.jsonl as SEPARATE files (docs/DATA.md section 4).

Per event: one derived question (where the event type supports one), one unanswerable
question (a field the memo does not state), the strike question (a `negative` when nothing
changes), and lookups to fill 5 questions (4 for ordinary dividends). Derived gold comes from
calc/contract_calc.py. A candidate whose answer appears in its own question text is skipped.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from datetime import date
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


def _context(gold: EventGold, qualifier: str = "") -> str:
    """How a derived question names the event, with the ratio when the memo has one."""
    ratio = gold.fields[FieldName.ADJUSTMENT_RATIO]
    if gold.event_type in _SPLITS and ratio.answerable:
        kind = (
            "reverse stock split" if gold.event_type == EventType.SPLIT_REVERSE else "stock split"
        )
        base = f"the {ratio.value} {kind}"
        return f"{base} {qualifier}" if qualifier else base
    return templates.event_phrase(gold.event_type, gold.ticker, qualifier)


def _derived(
    gold: EventGold, field: DerivedField, rng: random.Random, paraphrase: int, qualifier: str = ""
) -> tuple[Question, Answer] | None:
    """Try inputs in a seeded order until one has a clean, non-leaking answer."""
    ctx = _context(gold, qualifier)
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
    gold: EventGold, field: FieldName, paraphrase: int, qualifier: str = ""
) -> tuple[Question, Answer] | None:
    fg = gold.fields[field]
    text = templates.render_field(field, paraphrase, gold.event_type, gold.ticker, qualifier)
    value = canonical_field_value(field, fg.value) if fg.answerable else UNKNOWN
    if leaks(text, value):
        return None
    if not fg.answerable:
        qtype = QType.UNANSWERABLE
    elif field == FieldName.STRIKE_CHANGES and value is False:
        qtype = QType.NEGATIVE
    else:
        qtype = QType.LOOKUP
    return (
        Question(question_id="tmp", event_id=gold.event_id, qtype=qtype, field=field, text=text),
        Answer(question_id="tmp", gold_value=value, answerable=fg.answerable),
    )


def _questions_for_event(
    gold: EventGold, seed: int, qualifier: str = ""
) -> list[tuple[Question, Answer]]:
    rng = random.Random(f"{seed}:{gold.event_id}")
    na = _NOT_APPLICABLE.get(gold.event_type, set())
    fields = [f for f in FieldName if f not in na]
    answerable = [f for f in fields if gold.fields[f].answerable]
    unanswerable = [f for f in fields if not gold.fields[f].answerable]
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
        take(_derived(gold, field, rng, paraphrase(), qualifier))
        if len(chosen) > before:
            break

    # A nothing-changes strike question is the negative control; otherwise it is a plain lookup.
    if gold.fields[FieldName.STRIKE_CHANGES].answerable and (
        gold.fields[FieldName.STRIKE_CHANGES].value is False
    ):
        take(_field_question(gold, FieldName.STRIKE_CHANGES, paraphrase(), qualifier))

    rng.shuffle(unanswerable)
    for field in unanswerable:
        before = len(chosen)
        take(_field_question(gold, field, paraphrase(), qualifier))
        if len(chosen) > before:
            break

    rng.shuffle(answerable)
    for field in answerable:
        take(_field_question(gold, field, paraphrase(), qualifier))
    return chosen


# --------------------------------------------------------------------------- public API


def load_gold(gold_dir: Path) -> dict[str, EventGold]:
    golds = {}
    for path in sorted(gold_dir.glob("E[0-9][0-9][0-9].json")):
        g = EventGold.model_validate(json.loads(path.read_text(encoding="utf-8")))
        golds[g.event_id] = g
    return golds


def load_qualifiers(events_csv: Path) -> dict[str, str]:
    """event_id -> a short disambiguating phrase, only for events whose (ticker, event type)
    is shared with another event. Several Costco special dividends would otherwise produce
    word-for-word identical questions with different answers, which no closed-book model could
    answer uniquely. The announcement date is used because it is not a labeled field."""
    with events_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = Counter((r["ticker"], r["event_type"]) for r in rows)
    out = {}
    for r in rows:
        if groups[(r["ticker"], r["event_type"])] > 1:
            d = date.fromisoformat(r["announcement_date"])
            out[r["event_id"]] = f"announced {d.strftime('%B')} {d.day}, {d.year}"
    return out


def generate_questions(
    golds: dict[str, EventGold], seed: int = 0, qualifiers: dict[str, str] | None = None
) -> tuple[list[Question], list[Answer]]:
    qualifiers = qualifiers or {}
    questions: list[Question] = []
    answers: list[Answer] = []
    for event_id in sorted(golds):
        pairs = _questions_for_event(golds[event_id], seed, qualifiers.get(event_id, ""))
        for i, (q, a) in enumerate(pairs, start=1):
            qid = f"{event_id}-Q{i}"
            questions.append(q.model_copy(update={"question_id": qid}))
            answers.append(a.model_copy(update={"question_id": qid}))
    texts = Counter(q.text for q in questions)
    clashes = [t for t, n in texts.items() if n > 1]
    if clashes:
        raise ValueError(
            f"{len(clashes)} question texts are shared by several events: {clashes[:2]}"
        )
    return questions, answers


def write_jsonl(path: Path, rows: list[Question] | list[Answer]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")


def make_questions(
    gold_dir: Path, out_dir: Path, seed: int = 0, events_csv: Path | None = None
) -> tuple[Path, Path]:
    events_csv = events_csv or gold_dir.parent / "events.csv"
    qualifiers = load_qualifiers(events_csv) if events_csv.exists() else {}
    questions, answers = generate_questions(load_gold(gold_dir), seed, qualifiers)
    q_path, a_path = out_dir / "questions.jsonl", out_dir / "answers.jsonl"
    write_jsonl(q_path, questions)
    write_jsonl(a_path, answers)
    return q_path, a_path
