"""Event-list validation and the frozen dev/test split (`ov check-events`, roadmap Phase 2).

The split is by event: every question, memo, and variant of an event lands in the same split.
Once data/splits.json exists it is never regenerated; it can only be verified.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from optionverify.schemas import Event, EventType, Split

EVENTS_COLUMNS = [
    "event_id",
    "ticker",
    "issuer",
    "event_type",
    "memo_id",
    "memo_date",
    "announcement_date",
    "effective_date",
    "memo_url",
    "well_known",
    "split",
]

# (min, max) events per type from DATA.md section 1. Below min is an error, above max a warning.
TYPE_TARGETS: dict[EventType, tuple[int, int]] = {
    EventType.SPLIT_STANDARD: (10, 12),
    EventType.SPLIT_NONSTANDARD: (6, 8),
    EventType.SPLIT_REVERSE: (5, 6),
    EventType.DIVIDEND_SPECIAL: (5, 6),
    EventType.DIVIDEND_ORDINARY: (5, 6),
}
TOTAL_TARGET = (30, 40)
N_DEV = 8
SPLIT_SEED = 261


@dataclass
class CheckReport:
    events: list[Event] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _format_validation_error(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(x) for x in e["loc"]) or "row"
        parts.append(f"{loc}: {e['msg']}")
    return "; ".join(parts)


def load_events(path: Path, report: CheckReport) -> None:
    """Parse events.csv into report.events. Each bad row becomes an error with its line number."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if header != EVENTS_COLUMNS:
            report.errors.append(f"{path}: header must be exactly {','.join(EVENTS_COLUMNS)}")
            return
        for row in reader:
            cleaned = {k: (v or "").strip() for k, v in row.items() if k is not None}
            if None in row:  # more cells than header columns
                report.errors.append(f"line {reader.line_num}: too many cells (unquoted comma?)")
                continue
            try:
                report.events.append(Event.model_validate(cleaned))
            except ValidationError as err:
                eid = cleaned.get("event_id") or "?"
                msg = _format_validation_error(err)
                report.errors.append(f"line {reader.line_num} ({eid}): {msg}")


def _check_pdf(path: Path) -> str | None:
    """Return a problem description, or None if the file looks like a real PDF."""
    if not path.is_file():
        return f"missing PDF {path}"
    with path.open("rb") as f:
        if f.read(5) != b"%PDF-":
            return f"{path} is not a PDF (an HTML error page saved as .pdf?)"
    return None


def check_events(events_csv: Path, memos_dir: Path) -> CheckReport:
    """Validate types, dates, uniqueness, PDF presence, and counts per event type."""
    report = CheckReport()
    if not events_csv.is_file():
        report.errors.append(f"{events_csv} not found")
        return report
    load_events(events_csv, report)
    events = report.events

    for eid, n in Counter(e.event_id for e in events).items():
        if n > 1:
            report.errors.append(f"duplicate event_id {eid} ({n} rows)")
    for mid, n in Counter(e.memo_id for e in events).items():
        if n > 1:
            report.errors.append(f"memo_id {mid} is used by {n} events")

    for e in events:
        problem = _check_pdf(memos_dir / f"{e.memo_id}.pdf")
        if problem:
            report.errors.append(f"{e.event_id}: {problem}")
        if e.announcement_date > e.effective_date:
            report.warnings.append(f"{e.event_id}: announcement_date is after effective_date")
        if e.memo_date > e.effective_date:
            report.warnings.append(f"{e.event_id}: memo_date is after effective_date")

    counts = Counter(e.event_type for e in events)
    for etype, (lo, hi) in TYPE_TARGETS.items():
        n = counts.get(etype, 0)
        if n < lo:
            msg = f"{etype.value}: {n} events, need at least {lo} (target {lo}-{hi})"
            report.errors.append(msg)
        elif n > hi:
            report.warnings.append(f"{etype.value}: {n} events, above target {lo}-{hi}")
    lo, hi = TOTAL_TARGET
    if not lo <= len(events) <= hi:
        report.warnings.append(f"{len(events)} events in total, target {lo}-{hi}")
    return report


def assign_splits(
    events: list[Event], n_dev: int = N_DEV, seed: int = SPLIT_SEED
) -> dict[str, Split]:
    """Pick n_dev dev events covering every event type; the rest are test. Deterministic."""
    by_type: dict[EventType, list[str]] = {t: [] for t in EventType}
    for e in sorted(events, key=lambda e: e.event_id):
        by_type[e.event_type].append(e.event_id)
    empty = [t.value for t, ids in by_type.items() if not ids]
    if empty:
        raise ValueError(f"cannot cover every event type in dev; no events for {empty}")
    if not len(by_type) <= n_dev <= len(events):
        raise ValueError(f"n_dev={n_dev} must be between {len(by_type)} and {len(events)}")

    rng = random.Random(seed)
    dev = {rng.choice(by_type[t]) for t in EventType}  # one of each type
    rest = sorted(e.event_id for e in events if e.event_id not in dev)
    dev.update(rng.sample(rest, n_dev - len(dev)))
    return {
        e.event_id: (Split.DEV if e.event_id in dev else Split.TEST)
        for e in sorted(events, key=lambda e: e.event_id)
    }


def resolve_splits(report: CheckReport, splits_path: Path, seed: int = SPLIT_SEED) -> bool:
    """Write splits.json if it doesn't exist yet, else verify it. Returns True if written.

    Also checks that any `split` value filled in events.csv agrees with the assignment.
    Nothing is written if there are errors.
    """
    ids = {e.event_id for e in report.events}
    frozen = splits_path.exists()
    if frozen:
        raw = json.loads(splits_path.read_text(encoding="utf-8"))
        splits = {k: Split(v) for k, v in raw.items()}
        if set(splits) != ids:
            report.errors.append(
                f"{splits_path} is frozen but the event set changed "
                f"(added={sorted(ids - set(splits))}, removed={sorted(set(splits) - ids)}). "
                "Only delete splits.json if no runs have used it yet."
            )
            return False
    else:
        splits = assign_splits(report.events, seed=seed)

    n_errors = len(report.errors)
    for e in report.events:
        if e.split is not None and e.split != splits[e.event_id]:
            report.errors.append(
                f"{e.event_id}: events.csv says {e.split.value} but the split assignment says "
                f"{splits[e.event_id].value}; leave the csv `split` column blank"
            )
    if frozen or len(report.errors) > n_errors:
        return False

    splits_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.value for k, v in sorted(splits.items())}
    splits_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return True
