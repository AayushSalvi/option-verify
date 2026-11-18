"""Validate gold label files (`ov validate-gold`, roadmap Phase 4).

Checks, for final gold (data/gold/E*.json) and per-annotator drafts (data/gold/annotations/):
- the EventGold schema (all 9 fields, typed values, UNKNOWN <=> answerable=false);
- event metadata (ticker, event_type, memo_id) matches data/events.csv;
- every evidence quote is an exact substring of data/text/{memo_id}.txt at its offsets;
- final files only: reconciled=true, >= 2 annotators, and every event has a file.
Consistency with the usual OCC patterns (DOMAIN.md) is reported as warnings only: the memo wins.

`fill_offsets` lets annotators write just the quote: offsets are filled in when the quote occurs
exactly once in the memo text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from optionverify.events import CheckReport, load_events
from optionverify.schemas import (
    UNKNOWN,
    Event,
    EventGold,
    EventType,
    FieldName,
    canonical_field_value,
)

ANNOTATION_NAME_RE = re.compile(r"^(E\d{3})\.([A-Za-z0-9_-]+)\.json$")


@dataclass
class GoldReport:
    checked: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def read_memo_text(text_dir: Path, memo_id: str) -> str:
    return (text_dir / f"{memo_id}.txt").read_text(encoding="utf-8")


def find_all(text: str, quote: str) -> list[int]:
    """Start index of every (possibly overlapping) occurrence of quote in text."""
    starts, i = [], text.find(quote)
    while i != -1:
        starts.append(i)
        i = text.find(quote, i + 1)
    return starts


def fill_offsets(raw: dict[str, Any], text: str) -> list[str]:
    """Fill missing offsets in a raw gold dict, in place. Returns problems (missing/ambiguous)."""
    problems = []
    for name, fg in (raw.get("fields") or {}).items():
        if not isinstance(fg, dict) or fg.get("answerable") is not True:
            continue
        quote = fg.get("evidence")
        if not quote or fg.get("offsets") is not None:
            continue
        hits = find_all(text, quote)
        if len(hits) == 1:
            fg["offsets"] = [hits[0], hits[0] + len(quote)]
        elif not hits:
            problems.append(f"{name}: evidence is not an exact substring of the memo text")
        else:
            n = len(hits)
            problems.append(f"{name}: evidence occurs {n} times; quote more text or give offsets")
    return problems


def evidence_errors(gold: EventGold, text: str) -> list[str]:
    errors = []
    for name, fg in gold.fields.items():
        if not fg.answerable:
            continue
        start, end = fg.offsets
        if text[start:end] != fg.evidence:
            where = "not in the memo text" if fg.evidence not in text else "offsets point elsewhere"
            errors.append(f"{name.value}: evidence {where}")
    return errors


def _ratio(value: Any) -> tuple[float, float] | None:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)-for-(\d+(?:\.\d+)?)", str(value))
    return (float(m[1]), float(m[2])) if m else None


def consistency_warnings(gold: EventGold) -> list[str]:
    """Departures from the usual OCC adjustment patterns (DOMAIN.md). Worth a second look only."""
    v = {name: canonical_field_value(name, fg.value) for name, fg in gold.fields.items()}
    known = {name for name, x in v.items() if x != UNKNOWN}
    et, w = gold.event_type, []
    ratio = _ratio(v[FieldName.ADJUSTMENT_RATIO]) if FieldName.ADJUSTMENT_RATIO in known else None
    rule = v[FieldName.STRIKE_DIVISOR_OR_REDUCTION]

    if ratio:
        a, b = ratio
        shape_ok = {
            EventType.SPLIT_STANDARD: b == 1 and a > 1,
            EventType.SPLIT_NONSTANDARD: a > b and b != 1,
            EventType.SPLIT_REVERSE: a == 1 and b > 1,
        }.get(et, True)
        if not shape_ok:
            w.append(f"ratio {v[FieldName.ADJUSTMENT_RATIO]} is unusual for {et.value}")
        if et == EventType.SPLIT_STANDARD and FieldName.CONTRACTS_PER_ORIGINAL in known:
            if v[FieldName.CONTRACTS_PER_ORIGINAL] != a / b:
                w.append("standard split: contracts_per_original usually equals the ratio")
        if et == EventType.SPLIT_NONSTANDARD:
            # Observed in every 2015-2025 OCC memo we collected: contracts x1, strike / ratio,
            # deliverable AND multiplier 100 x ratio (e.g. 3-for-2: divisor 1.5, 150 / 150).
            r = a / b
            for fname, label in (
                (FieldName.NEW_DELIVERABLE_SHARES, "deliverable"),
                (FieldName.NEW_MULTIPLIER, "multiplier"),
            ):
                if fname in known and abs(v[fname] - 100 * r) > 1e-6:
                    w.append(f"non-standard split: {label} usually equals 100 x ratio")
            if FieldName.STRIKE_DIVISOR_OR_REDUCTION in known:
                expected = canonical_field_value(
                    FieldName.STRIKE_DIVISOR_OR_REDUCTION, f"divide by {r}"
                )
                if rule != expected:
                    w.append(f"non-standard split: strike rule is usually {expected!r}")
    if FieldName.STRIKE_CHANGES in known:
        changes = v[FieldName.STRIKE_CHANGES]
        if et in (EventType.SPLIT_STANDARD, EventType.SPLIT_NONSTANDARD) and not changes:
            w.append(f"{et.value}: strike usually changes")
        if et == EventType.SPLIT_REVERSE and changes:
            w.append(f"{et.value}: strike usually does not change")
        if et == EventType.DIVIDEND_ORDINARY and changes:
            w.append("ordinary dividend: strike should not change (negative control)")
        if FieldName.STRIKE_DIVISOR_OR_REDUCTION in known and changes == (rule == "none"):
            w.append(f"strike_changes={changes} contradicts strike rule {rule!r}")
    if et == EventType.DIVIDEND_SPECIAL and FieldName.STRIKE_DIVISOR_OR_REDUCTION in known:
        if not str(rule).startswith("reduce by"):
            w.append("special dividend: strike rule is usually 'reduce by X'")
    return w


def _schema_errors(err: ValidationError) -> list[str]:
    out = []
    for e in err.errors():
        loc = ".".join(str(x) for x in e["loc"]) or "record"
        out.append(f"{loc}: {e['msg']}")
    return out


def check_gold_dict(
    raw: dict[str, Any], events: dict[str, Event], text_dir: Path
) -> tuple[EventGold | None, list[str], list[str]]:
    """Validate one gold record. Returns (parsed gold or None, errors, warnings)."""
    try:
        gold = EventGold.model_validate(raw)
    except ValidationError as err:
        return None, _schema_errors(err), []
    errors = []
    event = events.get(gold.event_id)
    if event is None:
        return gold, [f"{gold.event_id} is not in events.csv"], []
    for attr in ("ticker", "event_type", "memo_id"):
        if getattr(gold, attr) != getattr(event, attr):
            errors.append(f"{attr} {getattr(gold, attr)!r} != events.csv {getattr(event, attr)!r}")
    text_path = text_dir / f"{gold.memo_id}.txt"
    if not text_path.is_file():
        errors.append(f"memo text {text_path} not found (run `ov ingest`)")
    else:
        errors += evidence_errors(gold, text_path.read_text(encoding="utf-8"))
    return gold, errors, consistency_warnings(gold)


def load_event_index(events_csv: Path) -> tuple[dict[str, Event], list[str]]:
    report = CheckReport()
    load_events(events_csv, report)
    return {e.event_id: e for e in report.events}, report.errors


def validate_gold(
    gold_dir: Path,
    events_csv: Path,
    text_dir: Path,
    *,
    annotations: bool = False,
    annotator: str | None = None,
    fill: bool = False,
    ann_dir: Path | None = None,
) -> GoldReport:
    """Validate final gold (default) or annotation drafts. `fill` writes missing offsets back.

    Drafts are read from `ann_dir` (default: gold_dir/annotations).
    """
    report = GoldReport()
    events, event_errors = load_event_index(events_csv)
    report.errors += [f"events.csv: {e}" for e in event_errors]

    if annotations:
        files = sorted((ann_dir or gold_dir / "annotations").glob("E*.json"))
        if annotator:
            files = [p for p in files if p.name.endswith(f".{annotator}.json")]
    else:
        files = sorted(gold_dir.glob("E*.json"))

    seen = set()
    for path in files:
        tag = path.name
        if annotations:
            m = ANNOTATION_NAME_RE.match(path.name)
            if not m:
                report.errors.append(f"{tag}: name must be {{event_id}}.{{annotator}}.json")
                continue
            name_event, name_annotator = m[1], m[2]
        else:
            name_event, name_annotator = path.stem, None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            report.errors.append(f"{tag}: invalid JSON ({err})")
            continue
        if fill and isinstance(raw, dict) and raw.get("memo_id"):
            text_path = text_dir / f"{raw['memo_id']}.txt"
            if text_path.is_file():
                problems = fill_offsets(raw, text_path.read_text(encoding="utf-8"))
                report.errors += [f"{tag}: {p}" for p in problems]
                path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8", newline="\n")
        gold, errors, warnings = check_gold_dict(raw, events, text_dir)
        report.checked.append(tag)
        report.errors += [f"{tag}: {e}" for e in errors]
        report.warnings += [f"{tag}: {w}" for w in warnings]
        if gold is None:
            continue
        if gold.event_id != name_event:
            report.errors.append(f"{tag}: event_id {gold.event_id} does not match the file name")
        if annotations:
            if gold.annotators != [name_annotator]:
                report.errors.append(f"{tag}: annotators must be [{name_annotator!r}]")
        else:
            if not gold.reconciled:
                report.errors.append(f"{tag}: final gold must have reconciled=true")
            if len(set(gold.annotators)) < 2:
                report.errors.append(f"{tag}: final gold needs at least 2 annotators")
        seen.add(gold.event_id)

    missing = sorted(set(events) - seen)
    if missing and (not annotations or annotator):
        who = f"annotator {annotator!r}" if annotations else "final gold"
        report.errors.append(f"no {who} file for {len(missing)} event(s): {missing}")
    return report
