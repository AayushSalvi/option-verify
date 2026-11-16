"""Make internally consistent edits to a memo field (E2 counterfactuals).

Phase 13. Spec: docs/EXPERIMENTS.md E2, docs/DATA.md section 6.

Three fields are perturbed, each at a small and a large magnitude:

| field                 | eligible events         | small         | large        |
|-----------------------|-------------------------|---------------|--------------|
| adjustment_ratio      | standard splits (N-for-1) | N -> N+1    | N -> 5N      |
| new_deliverable_shares| standard + non-standard | +10 shares    | 1000 shares  |
| effective_date        | every event             | +/-1 business day | +/-1 year |

An edit changes every mention of the value AND every dependent term: a ratio change also
updates the contract multiplier, the strike divisor and every row of the strike table; a
deliverable change also updates the new multiplier and the dollar examples; a date change
moves the nearby record / payable / memo dates by the same amount. Each edit is validated
(`validate_edit`) before it is kept: the old value must not survive anywhere, and the
typed extractor must read the new value back. An edit that fails validation is rejected, not
written.

Edited memos are experimental counterfactuals: they live only under data/counterfactual/,
are marked `authentic: false` in index.jsonl, and carry no marker inside the text (the model
is never told which kind of memo it got).
"""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from optionverify.questions import templates
from optionverify.questions.generate import leaks
from optionverify.schemas import (
    UNKNOWN,
    Answer,
    CounterfactualVariant,
    Event,
    EventGold,
    EventType,
    FieldName,
    Magnitude,
    QType,
    Question,
    Value,
)
from optionverify.verify.typed_verifier import extract_fields

SHORT = {
    FieldName.ADJUSTMENT_RATIO: "ratio",
    FieldName.NEW_DELIVERABLE_SHARES: "deliverable",
    FieldName.EFFECTIVE_DATE: "date",
}
ELIGIBLE_TYPES: dict[FieldName, set[EventType]] = {
    FieldName.ADJUSTMENT_RATIO: {EventType.SPLIT_STANDARD},
    FieldName.NEW_DELIVERABLE_SHARES: {EventType.SPLIT_STANDARD, EventType.SPLIT_NONSTANDARD},
    FieldName.EFFECTIVE_DATE: set(EventType),
}
DATE_WINDOW_DAYS = 60  # dates this close to the effective date move with it


class PerturbError(ValueError):
    """The memo can't be edited consistently (unexpected layout or an inconsistent original)."""


@dataclass(frozen=True)
class Variant:
    meta: CounterfactualVariant
    text: str
    question: Question
    answer: Answer


# --------------------------------------------------------------------------- new values


def perturbed_value(
    field: FieldName, original: Value, magnitude: Magnitude, rng: random.Random
) -> Value:
    if field == FieldName.ADJUSTMENT_RATIO:
        m = re.fullmatch(r"(\d+)-for-1", str(original))
        if not m:
            raise PerturbError(f"ratio {original!r} is not N-for-1")
        n = int(m[1])
        return f"{n + 1 if magnitude == Magnitude.SMALL else 5 * n}-for-1"
    if field == FieldName.NEW_DELIVERABLE_SHARES:
        if not isinstance(original, int | float) or isinstance(original, bool):
            raise PerturbError(f"deliverable {original!r} is not a number")
        d = int(original)
        return d + 10 if magnitude == Magnitude.SMALL else 1000
    if field == FieldName.EFFECTIVE_DATE:
        eff = date.fromisoformat(str(original))
        sign = rng.choice([-1, 1])
        if magnitude == Magnitude.SMALL:
            return _add_business_days(eff, sign).isoformat()
        return _add_years(eff, sign).isoformat()
    raise PerturbError(f"field {field.value} is not perturbed")


def _add_business_days(d: date, n: int) -> date:
    step = 1 if n > 0 else -1
    while n:
        d += timedelta(days=step)
        if d.weekday() < 5:
            n -= step
    return d


def _add_years(d: date, n: int) -> date:
    try:
        return d.replace(year=d.year + n)
    except ValueError:  # Feb 29
        return d.replace(year=d.year + n, day=28)


# --------------------------------------------------------------------------- number helpers


def _fmt_like(template: str, value: float) -> str:
    """Format `value` with the same number of decimals as `template` ('2.00' -> '3.00')."""
    decimals = len(template.split(".")[1]) if "." in template else 0
    return f"{value:.{decimals}f}"


def _round(value: Decimal, decimals: int) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


# --------------------------------------------------------------------------- ratio edit


def edit_ratio(text: str, old_n: int, new_n: int) -> str:
    """N-for-1 -> N'-for-1 everywhere, plus the contract multiplier, strike divisor and every
    strike-table row that follows the old rule."""
    phrase = re.compile(
        rf"(?<![\d.]){old_n}(\s*[- ]?\s*)(for)(\s*[- ]?\s*)1(?![\d.])", re.IGNORECASE
    )
    text = phrase.sub(lambda m: f"{new_n}{m[1]}{m[2]}{m[3]}1", text)

    def swap(label: str, pattern: str) -> None:
        nonlocal text
        rx = re.compile(rf"({pattern}\s*:\s*)(\d+(?:\.\d+)?)", re.IGNORECASE)
        found = rx.findall(text)
        if not found:
            raise PerturbError(f"no '{label}' line to update")
        if any(float(v) != old_n for _, v in found):
            raise PerturbError(f"'{label}' is not {old_n} in the original memo")
        text = rx.sub(lambda m: m[1] + _fmt_like(m[2], new_n), text)

    swap("Contract Multiplier", r"Contract\s+Multiplier")
    swap("Strike Divisor", r"Strike\s+Divisor")

    row = re.compile(r"^(\s*)(\d+(?:\.\d+)?)(\s+)(\d+(?:\.\d+)?)(\s*)$", re.MULTILINE)

    def table_row(m: re.Match[str]) -> str:
        old, new = Decimal(m[2]), m[4]
        decimals = len(new.split(".")[1]) if "." in new else 0
        if _round(old / old_n, decimals) != Decimal(new):
            return m[0]  # not a strike-table row under the old rule: leave it alone
        return f"{m[1]}{m[2]}{m[3]}{_round(old / new_n, decimals)}{m[5]}"

    return row.sub(table_row, text)


# --------------------------------------------------------------------------- deliverable edit

_EXAMPLE_RE = re.compile(
    r"(?P<x>\d[\d,]*(?:\.\d+)?)(?P<mid>\s+(?:will\s+equal|equals|yields)\s+\$)"
    r"(?P<y>[\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)


def edit_deliverable(text: str, old: int, new: int) -> str:
    """Deliverable shares -> new; the new multiplier follows when it equalled the deliverable
    (as it does in these memos), and the 'premium 1.50 equals $150' examples are recomputed."""
    deliv = re.compile(r"(Deliverable\s+Per\s+Contract\s*:\s*)(\d+(?:\.\d+)?)", re.IGNORECASE)
    found = deliv.findall(text)
    if not found:
        raise PerturbError("no 'Deliverable Per Contract' line to update")
    if any(float(v) != old for _, v in found):
        raise PerturbError(f"deliverable is not {old} in the original memo")
    text = deliv.sub(lambda m: m[1] + str(new), text)

    mult = re.compile(r"(New\s+Multiplier\s*:\s*)(\d+(?:\.\d+)?)", re.IGNORECASE)
    if any(float(m[2]) == old for m in mult.finditer(text)):
        text = mult.sub(lambda m: m[1] + str(new) if float(m[2]) == old else m[0], text)

        def example(m: re.Match[str]) -> str:
            x = Decimal(m["x"].replace(",", ""))
            y_text = m["y"]
            if x * old != Decimal(y_text.replace(",", "")):
                return m[0]  # not a multiplier example
            decimals = len(y_text.split(".")[1]) if "." in y_text else 0
            y = f"{x * new:,.{decimals}f}" if "," in y_text else f"{x * new:.{decimals}f}"
            return f"{m['x']}{m['mid']}{y}"

        text = _EXAMPLE_RE.sub(example, text)
    return text


# --------------------------------------------------------------------------- date edit

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]  # fmt: skip
_MONTH_NUM = {m: i + 1 for i, m in enumerate(_MONTHS)} | {
    m[:3]: i + 1 for i, m in enumerate(_MONTHS)
}
_NAMED = re.compile(
    r"\b(?P<mon>[A-Za-z]{3,9})(?P<dot>\.?)(?P<s1>\s+)(?P<day>\d{1,2})(?P<comma>,?)(?P<s2>\s+)"
    r"(?P<year>\d{4})\b"
)
_NUMERIC = re.compile(r"(?<![\d/])(?P<m>\d{1,2})/(?P<d>\d{1,2})/(?P<y>\d{4}|\d{2})(?![\d/])")


def _month_name(num: int, like: str) -> str:
    full = _MONTHS[num - 1]
    name = full if len(like) > 3 else full[:3]
    return name.upper() if like.isupper() else name.capitalize()


def _pad_like(value: int, like: str) -> str:
    return f"{value:02d}" if like.startswith("0") else str(value)


def moved_date(d: date, old: date, new: date) -> date | None:
    """Where date `d` goes when the effective date moves old -> new (None: it stays)."""
    if d == old:
        return new
    return d + (new - old) if abs((d - old).days) <= DATE_WINDOW_DAYS else None


def edit_date(text: str, old: date, new: date) -> str:
    """Every date token equal to `old` becomes `new`; other dates within DATE_WINDOW_DAYS of it
    (record, payable, mail, memo date) move by the same number of days. Formats are kept."""

    def moved(d: date) -> date | None:
        return moved_date(d, old, new)

    def named(m: re.Match[str]) -> str:
        num = _MONTH_NUM.get(m["mon"].lower())
        if num is None:
            return m[0]
        try:
            d = date(int(m["year"]), num, int(m["day"]))
        except ValueError:
            return m[0]
        nd = moved(d)
        if nd is None:
            return m[0]
        return (f"{_month_name(nd.month, m['mon'])}{m['dot']}{m['s1']}{nd.day}{m['comma']}"
                f"{m['s2']}{nd.year}")  # fmt: skip

    def numeric(m: re.Match[str]) -> str:
        year = int(m["y"]) + (2000 if len(m["y"]) == 2 else 0)
        try:
            d = date(year, int(m["m"]), int(m["d"]))
        except ValueError:
            return m[0]
        nd = moved(d)
        if nd is None:
            return m[0]
        y = f"{nd.year % 100:02d}" if len(m["y"]) == 2 else str(nd.year)
        return f"{_pad_like(nd.month, m['m'])}/{_pad_like(nd.day, m['d'])}/{y}"

    return _NUMERIC.sub(numeric, _NAMED.sub(named, text))


def date_tokens(text: str) -> list[date]:
    """Every date the memo writes out, in either format."""
    out = []
    for m in _NAMED.finditer(text):
        num = _MONTH_NUM.get(m["mon"].lower())
        if num:
            try:
                out.append(date(int(m["year"]), num, int(m["day"])))
            except ValueError:
                continue
    for m in _NUMERIC.finditer(text):
        try:
            out.append(
                date(int(m["y"]) + (2000 if len(m["y"]) == 2 else 0), int(m["m"]), int(m["d"]))
            )
        except ValueError:
            continue
    return out


# --------------------------------------------------------------------------- validation


def validate_edit(
    edited: str, original: str, field: FieldName, old: Value, new: Value
) -> list[str]:
    """Problems with an edit; empty means internally consistent."""
    problems: list[str] = []
    if edited == original:
        return ["edit changed nothing"]
    ex = extract_fields(edited)
    if ex.get(field) != new:
        problems.append(f"extractor reads {ex.get(field)!r}, expected {new!r}")
    if field == FieldName.ADJUSTMENT_RATIO:
        n = int(str(new).split("-")[0])
        if ex.get(FieldName.STRIKE_DIVISOR_OR_REDUCTION) != f"divide by {n}":
            problems.append("strike divisor not updated")
        if ex.get(FieldName.CONTRACTS_PER_ORIGINAL) != n:
            problems.append("contract multiplier not updated")
        old_n = int(str(old).split("-")[0])
        if re.search(rf"(?<![\d.]){old_n}\s*[- ]?\s*for\s*[- ]?\s*1(?![\d.])", edited, re.I):
            problems.append("old ratio still appears")
    elif field == FieldName.NEW_DELIVERABLE_SHARES:
        if re.search(rf"Per\s+Contract\s*:\s*{old}(?![\d.])", edited, re.IGNORECASE):
            problems.append("old deliverable still appears")
        was = extract_fields(original).get(FieldName.NEW_MULTIPLIER)
        if was == old and ex.get(FieldName.NEW_MULTIPLIER) != new:
            problems.append("new multiplier not updated with the deliverable")
    elif field == FieldName.EFFECTIVE_DATE:
        o, n = date.fromisoformat(str(old)), date.fromisoformat(str(new))
        # Every date in the memo must have moved exactly as intended. (Comparing the whole list,
        # not "the old date is gone": a record date one day before the ex-date legitimately
        # lands on the old ex-date when the whole block shifts a day.)
        expected = sorted(moved_date(d, o, n) or d for d in date_tokens(original))
        if sorted(date_tokens(edited)) != expected:
            problems.append("dates did not move as one block")
    return problems


# --------------------------------------------------------------------------- variants


def make_variant(
    event: Event,
    gold: EventGold,
    memo_text: str,
    field: FieldName,
    magnitude: Magnitude,
    seed: int = 0,
) -> Variant:
    """One edited memo plus its metadata, question and answer. Raises PerturbError if the
    memo can't be edited consistently."""
    if event.event_type not in ELIGIBLE_TYPES[field]:
        raise PerturbError(f"{event.event_type.value} events are not perturbed on {field.value}")
    fg = gold.fields[field]
    if not fg.answerable or fg.value == UNKNOWN:
        raise PerturbError(f"{field.value} is not stated in {event.event_id}'s memo")
    variant_id = f"{event.event_id}-{SHORT[field]}-{magnitude.value}"
    rng = random.Random(f"{seed}:{variant_id}")
    old = fg.value
    new = perturbed_value(field, old, magnitude, rng)

    if field == FieldName.ADJUSTMENT_RATIO:
        edited = edit_ratio(memo_text, int(str(old).split("-")[0]), int(str(new).split("-")[0]))
    elif field == FieldName.NEW_DELIVERABLE_SHARES:
        edited = edit_deliverable(memo_text, int(old), int(new))
    else:
        edited = edit_date(memo_text, date.fromisoformat(str(old)), date.fromisoformat(str(new)))

    problems = validate_edit(edited, memo_text, field, old, new)
    if problems:
        raise PerturbError(f"{variant_id}: " + "; ".join(problems))

    paraphrase = rng.randrange(2)
    qtext = templates.render_field(field, paraphrase, event.event_type, event.ticker)
    if leaks(qtext, new) or leaks(qtext, old):
        raise PerturbError(f"{variant_id}: question text contains the answer")
    qid = f"{variant_id}-Q1"
    return Variant(
        meta=CounterfactualVariant(
            variant_id=variant_id,
            event_id=event.event_id,
            source_memo_id=event.memo_id,
            field=field,
            original_value=old,
            new_value=new,
            magnitude=magnitude,
            authentic=False,
        ),  # fmt: skip
        text=edited,
        question=Question(
            question_id=qid, event_id=event.event_id, qtype=QType.LOOKUP, field=field, text=qtext
        ),
        answer=Answer(
            question_id=qid,
            gold_value=new,
            answerable=True,
            derivation=f"edited memo: {old} -> {new} (authentic value: {old})",
        ),
    )


# --------------------------------------------------------------------------- selection


def eligible_fields(event_type: EventType) -> list[FieldName]:
    return [f for f, types in ELIGIBLE_TYPES.items() if event_type in types]


def select_events(events: list[Event], n: int = 15, seed: int = 0) -> list[Event]:
    """About n events, half well-known and half obscure, preferring events that can be edited
    on the most fields, with at most one Costco event (the collection report's note)."""
    rng = random.Random(f"{seed}:select")
    pools = {True: [], False: []}
    for e in events:
        pools[e.well_known].append(e)
    for pool in pools.values():
        rng.shuffle(pool)
        pool.sort(key=lambda e: -len(eligible_fields(e.event_type)))
    chosen: list[Event] = []
    costco = 0
    for well_known, quota in ((True, (n + 1) // 2), (False, n // 2)):
        taken = 0
        for e in pools[well_known]:
            if taken == quota:
                break
            if e.ticker == "COST":
                if costco:
                    continue
                costco += 1
            chosen.append(e)
            taken += 1
    return sorted(chosen, key=lambda e: e.event_id)


# --------------------------------------------------------------------------- output


def load_events(path: Path) -> list[Event]:
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Event.model_validate({k: (v or "").strip() for k, v in row.items()})
            for row in csv.DictReader(f)
        ]


def make_counterfactuals(
    data_dir: Path = Path("data"), out_dir: Path | None = None, n_events: int = 15, seed: int = 0
) -> dict[str, object]:
    out_dir = out_dir or data_dir / "counterfactual"
    events = select_events(load_events(data_dir / "events.csv"), n_events, seed)
    variants: list[Variant] = []
    rejected: list[str] = []
    for event in events:
        gold = EventGold.model_validate_json(
            (data_dir / "gold" / f"{event.event_id}.json").read_text(encoding="utf-8")
        )
        text = (data_dir / "text" / f"{event.memo_id}.txt").read_text(encoding="utf-8")
        for field in eligible_fields(event.event_type):
            for magnitude in (Magnitude.SMALL, Magnitude.LARGE):
                try:
                    variants.append(make_variant(event, gold, text, field, magnitude, seed))
                except PerturbError as exc:
                    rejected.append(str(exc))
    out_dir.mkdir(parents=True, exist_ok=True)
    for v in variants:
        path = out_dir / v.meta.event_id / f"{v.meta.variant_id}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(v.text, encoding="utf-8")
    _write_jsonl(out_dir / "index.jsonl", [v.meta.model_dump(mode="json") for v in variants])
    _write_jsonl(
        out_dir / "questions.jsonl", [v.question.model_dump(mode="json") for v in variants]
    )
    _write_jsonl(out_dir / "answers.jsonl", [v.answer.model_dump(mode="json") for v in variants])
    return {
        "events": [e.event_id for e in events],
        "variants": len(variants),
        "rejected": rejected,
        "path": str(out_dir),
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
