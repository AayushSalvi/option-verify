"""Annotation templates and the final merge (`ov gold-template`, `ov gold-merge`, Phase 4).

Merge rule per field: if the two annotators agree (see agreement.same_answer), keep that answer
(canonical value, first annotator's evidence). Otherwise data/gold/reconcile/{event_id}.json
must say `choose: "<annotator>"` or `choose: "custom"` with a `custom` answer; the merge refuses
to guess. A `choose` on a field the annotators agreed on is a deliberate human override.
Resolution notes are kept in the final file's `notes`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from optionverify.gold.agreement import same_answer
from optionverify.gold.validate import fill_offsets
from optionverify.schemas import Event, EventGold, FieldName, canonical_field_value


def make_template(event: Event, annotator: str) -> dict[str, Any]:
    """A blank annotation for one event: metadata prefilled, every field null."""
    return {
        "event_id": event.event_id,
        "ticker": event.ticker,
        "event_type": event.event_type.value,
        "memo_id": event.memo_id,
        "fields": {
            f.value: {"value": None, "answerable": None, "evidence": None, "offsets": None}
            for f in FieldName
        },
        "notes": "",
        "annotators": [annotator],
        "reconciled": False,
    }


class MergeError(ValueError):
    pass


def merge_event(
    annotations: dict[str, EventGold], resolution: dict[str, Any] | None, memo_text: str
) -> EventGold:
    """Combine two validated annotations of one event into reconciled final gold."""
    if len(annotations) < 2:
        raise MergeError(f"need 2 annotations, found {sorted(annotations)}")
    (name_a, gold_a), (name_b, gold_b) = sorted(annotations.items())[:2]
    choices = (resolution or {}).get("fields", {})
    fields: dict[str, Any] = {}
    notes: list[str] = []
    unresolved: list[str] = []

    for fname in FieldName:
        a, b = gold_a.fields[fname], gold_b.fields[fname]
        agreed = same_answer(fname, a, b)
        pick = choices.get(fname.value) or {}
        who = pick.get("choose")
        if agreed and not who:
            chosen = a.model_dump()
        else:
            # A disagreement needs a choice; a choice on an agreed field is a human override.
            if who in (name_a, name_b):
                chosen = annotations[who].fields[fname].model_dump()
            elif who == "custom" and isinstance(pick.get("custom"), dict):
                custom = pick["custom"]
                chosen = {
                    "value": custom.get("value"),
                    "answerable": custom.get("answerable"),
                    "evidence": custom.get("evidence"),
                    "offsets": custom.get("offsets"),
                }
            else:
                unresolved.append(fname.value)
                continue
            if pick.get("note"):
                notes.append(f"{fname.value}: {pick['note']}")
            action = "overrode agreed answer with" if agreed else "resolved as"
            notes.append(f"{fname.value}: {action} {who}")
        chosen["value"] = canonical_field_value(fname, chosen["value"])
        fields[fname.value] = chosen

    if unresolved:
        raise MergeError(f"unresolved disagreements: {unresolved} (set `choose` in reconcile file)")

    for name, g in ((name_a, gold_a), (name_b, gold_b)):
        if g.notes:
            notes.append(f"[{name}] {g.notes}")
    raw = {
        "event_id": gold_a.event_id,
        "ticker": gold_a.ticker,
        "event_type": gold_a.event_type.value,
        "memo_id": gold_a.memo_id,
        "fields": fields,
        "notes": " | ".join(notes),
        "annotators": [name_a, name_b],
        "reconciled": True,
    }
    problems = fill_offsets(raw, memo_text)
    if problems:
        raise MergeError("; ".join(problems))
    return EventGold.model_validate(raw)


def write_gold(gold: EventGold, gold_dir: Path) -> Path:
    path = gold_dir / f"{gold.event_id}.json"
    path.write_text(gold.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    return path
