"""Per-field agreement between two annotators (`ov gold-agreement`, roadmap Phase 4).

Two annotations of a field agree when their canonical values and their `answerable` flags are
equal; evidence wording may differ. Outputs:
- results/tables/gold_agreement.csv: one row per (event, field);
- data/gold/reconcile/{event_id}.json: only the disagreeing fields, each with both answers and
  a `choose` slot for the human ("<annotator>" or "custom"). Re-running keeps choices already made.

`ov gold-check` is the human check of the final gold: one annotator's blind labels (kept in
their own folder, outside annotations/) against data/gold/{event_id}.json, field by field.
It writes results/tables/gold_human_check.csv and never edits gold or reconcile files.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from optionverify.gold.validate import ANNOTATION_NAME_RE, check_gold_dict, load_event_index
from optionverify.schemas import EventGold, FieldGold, FieldName, canonical_field_value

CSV_COLUMNS = [
    "event_id",
    "field",
    "annotator_a",
    "value_a",
    "answerable_a",
    "annotator_b",
    "value_b",
    "answerable_b",
    "agree",
]
CHECK_COLUMNS = [*CSV_COLUMNS, "evidence_a", "evidence_b"]
GOLD = "gold"


@dataclass
class AgreementReport:
    rows: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped_events: list[str] = field(default_factory=list)  # fewer than 2 annotations

    def rate(self, field_name: str | None = None) -> float:
        rows = [r for r in self.rows if field_name is None or r["field"] == field_name]
        return sum(r["agree"] for r in rows) / len(rows) if rows else float("nan")

    @property
    def disagreements(self) -> list[dict[str, Any]]:
        return [r for r in self.rows if not r["agree"]]


def load_annotations(ann_dir: Path) -> tuple[dict[str, dict[str, EventGold]], list[str]]:
    """{event_id: {annotator: EventGold}} for every annotation file that passes the schema."""
    out: dict[str, dict[str, EventGold]] = defaultdict(dict)
    errors = []
    for path in sorted(ann_dir.glob("E*.json")):
        m = ANNOTATION_NAME_RE.match(path.name)
        if not m:
            continue
        try:
            out[m[1]][m[2]] = EventGold.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as err:
            errors.append(
                f"{path.name}: not a valid annotation ({err.error_count()} error(s)); "
                "run `ov validate-gold --annotations`"
            )
    return dict(out), errors


def same_answer(name: FieldName, a: FieldGold, b: FieldGold) -> bool:
    va, vb = canonical_field_value(name, a.value), canonical_field_value(name, b.value)
    return a.answerable == b.answerable and type(va) is type(vb) and va == vb


def compare(annotations: dict[str, dict[str, EventGold]]) -> AgreementReport:
    report = AgreementReport()
    for event_id in sorted(annotations):
        by_annotator = annotations[event_id]
        if len(by_annotator) < 2:
            report.skipped_events.append(event_id)
            continue
        if len(by_annotator) > 2:
            n = len(by_annotator)
            report.errors.append(f"{event_id}: {n} annotators; comparing the first 2")
        (name_a, gold_a), (name_b, gold_b) = sorted(by_annotator.items())[:2]
        for fname in FieldName:
            report.rows.append(_row(event_id, fname, name_a, gold_a, name_b, gold_b))
    return report


def _row(
    event_id: str, fname: FieldName, name_a: str, gold_a: EventGold, name_b: str, gold_b: EventGold
) -> dict[str, Any]:
    a, b = gold_a.fields[fname], gold_b.fields[fname]
    return {
        "event_id": event_id,
        "field": fname.value,
        "annotator_a": name_a,
        "value_a": a.value,
        "answerable_a": a.answerable,
        "annotator_b": name_b,
        "value_b": b.value,
        "answerable_b": b.answerable,
        "agree": same_answer(fname, a, b),
        "evidence_a": a.evidence,
        "evidence_b": b.evidence,
    }


def load_check_annotations(
    ann_dir: Path, annotator: str, events_csv: Path, text_dir: Path
) -> tuple[dict[str, EventGold], dict[str, list[str]]]:
    """One annotator's files that pass full validation, and the problems of those that don't.

    Unfinished templates simply show up as not ready, so a partial pass can be checked.
    """
    events, event_errors = load_event_index(events_csv)
    ready: dict[str, EventGold] = {}
    not_ready: dict[str, list[str]] = {"events.csv": event_errors} if event_errors else {}
    for path in sorted(ann_dir.glob(f"E*.{annotator}.json")):
        m = ANNOTATION_NAME_RE.match(path.name)
        if not m or m[2] != annotator:
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            not_ready[m[1]] = [f"invalid JSON ({err})"]
            continue
        gold, errors, _ = check_gold_dict(raw, events, text_dir)
        if gold is not None and gold.event_id != m[1]:
            errors.append(f"event_id {gold.event_id} does not match the file name")
        if gold is None or errors:
            not_ready[m[1]] = errors
        else:
            ready[m[1]] = gold
    return ready, not_ready


def compare_to_gold(
    annotations: dict[str, EventGold], gold: dict[str, EventGold], annotator: str
) -> AgreementReport:
    """Field-by-field agreement of one annotator with the final gold, on the events both have."""
    report = AgreementReport()
    for event_id in sorted(gold):
        if event_id not in annotations:
            report.skipped_events.append(event_id)
            continue
        for fname in FieldName:
            report.rows.append(
                _row(event_id, fname, annotator, annotations[event_id], GOLD, gold[event_id])
            )
    return report


def load_final_gold(gold_dir: Path) -> dict[str, EventGold]:
    return {
        p.stem: EventGold.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(gold_dir.glob("E*.json"))
    }


def write_csv(report: AgreementReport, path: Path, columns: list[str] = CSV_COLUMNS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for r in report.rows:
            writer.writerow(
                {**r, "value_a": json.dumps(r["value_a"]), "value_b": json.dumps(r["value_b"])}
            )


def write_reconcile_files(
    report: AgreementReport, annotations: dict[str, dict[str, EventGold]], out_dir: Path
) -> list[Path]:
    """One file per event with disagreements. Existing human choices are preserved."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in report.disagreements:
        by_event[r["event_id"]].append(r)
    written = []
    for event_id, rows in sorted(by_event.items()):
        path = out_dir / f"{event_id}.json"
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"fields": {}}
        fields = {}
        for r in rows:
            prev = old["fields"].get(r["field"], {})
            answers = {
                name: annotations[event_id][name].fields[FieldName(r["field"])].model_dump()
                for name in (r["annotator_a"], r["annotator_b"])
            }
            fields[r["field"]] = {
                "answers": answers,
                "choose": prev.get("choose"),  # an annotator name, or "custom"
                "custom": prev.get("custom"),  # {"value", "answerable", "evidence"} if custom
                "note": prev.get("note", ""),
            }
        for name, entry in old["fields"].items():  # keep human overrides of agreed fields
            if name not in fields and entry.get("choose"):
                fields[name] = entry
        path.write_text(
            json.dumps({"event_id": event_id, "fields": fields}, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        written.append(path)
    return written
