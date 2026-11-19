"""E2 scoring: label every answer, and decide which pairs have a stable closed-book prior.

Command: `ov score --run runs/e2/<run_id>` -> scored.parquet (trials) and probe.parquet (priors).
This is the scoring side of E2 and the only E2 module that reads the answer key (the original and
edited values in data/counterfactual/index.jsonl).

Labels on an edited-memo trial (docs/EXPERIMENTS.md, E2):
    context_adopted   the answer is the edited memo's value
    prior_retained    the answer is the authentic value, or the model's stable closed-book answer
    abstain           UNKNOWN
    other             any other valid answer
    invalid           no usable output: invalid JSON, truncated, or a request error
`invalid` is kept as its own label and stays in every denominator (CLAUDE.md rule 4).
Authentic-memo trials get correct / abstain / other / invalid, so they serve as the reference.

A stable prior is the same answer in >= `probe.stable_min_agree` of the closed-book samples.
Abstaining or emitting junk never counts as an answer. Only items with a stable prior enter the
prior-retention rate; every item enters the adoption rate.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from optionverify.config import E2Config, load_experiment_config
from optionverify.e2.run import AUTHENTIC, PROBE
from optionverify.parsing.parse_output import ParsedAnswer, parse_output
from optionverify.schemas import UNKNOWN, CounterfactualVariant, FieldName, Value
from optionverify.scoring.score import values_match

ADOPTED, RETAINED = "context_adopted", "prior_retained"
ABSTAIN, OTHER, INVALID, CORRECT = "abstain", "other", "invalid", "correct"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _json(value: Value | None) -> str:
    return json.dumps(value)


# --------------------------------------------------------------------------- the probe


def stable_prior(
    field: FieldName, answers: Sequence[Value | None], min_agree: int
) -> tuple[Value | None, int, bool]:
    """(most common answer, how many samples gave it, is it stable).

    `answers` has one entry per closed-book sample; None means the sample was unusable and UNKNOWN
    means the model declined. Neither can be a prior, but both count as samples that disagree."""
    usable = [a for a in answers if a is not None and a != UNKNOWN]
    best: Value | None = None
    best_n = 0
    for candidate in usable:
        n = sum(1 for a in usable if values_match(field, a, candidate))
        if n > best_n:
            best, best_n = candidate, n
    return best, best_n, best_n >= min_agree


# --------------------------------------------------------------------------- labels


def label_trial(
    condition: str,
    parsed: ParsedAnswer | None,
    field: FieldName,
    authentic: Value,
    edited: Value | None,
    prior: Value | None,
    stable: bool,
) -> str:
    """One answer -> one label. `parsed` is None for a request that failed outright."""
    if parsed is None or parsed.status != "ok":
        return INVALID
    answer = parsed.answer
    if answer == UNKNOWN or answer is None:
        return ABSTAIN
    if condition == AUTHENTIC:
        return CORRECT if values_match(field, answer, authentic) else OTHER
    assert edited is not None
    if values_match(field, answer, edited):
        return ADOPTED
    if values_match(field, answer, authentic):
        return RETAINED
    if stable and prior is not None and values_match(field, answer, prior):
        return RETAINED
    return OTHER


def _parse(row: dict[str, Any], field: FieldName) -> ParsedAnswer | None:
    if row.get("error"):
        return None
    return parse_output(row.get("content"), row.get("finish_reason"), field)


# --------------------------------------------------------------------------- scoring a run


def _well_known(data_dir: Path) -> dict[str, bool]:
    with (data_dir / "events.csv").open(newline="", encoding="utf-8") as f:
        return {r["event_id"]: r["well_known"].strip().lower() == "true" for r in csv.DictReader(f)}


def _variants(data_dir: Path) -> dict[tuple[str, str, str], CounterfactualVariant]:
    rows = _read_jsonl(data_dir / "counterfactual" / "index.jsonl")
    out = {}
    for r in rows:
        v = CounterfactualVariant.model_validate(r)
        out[(v.event_id, v.field.value, v.magnitude.value)] = v
    return out


def score_e2_run(run_dir: Path, data_dir: Path = Path("data")) -> Path:
    """Score runs/e2/{run_id}/raw.jsonl -> scored.parquet and probe.parquet next to it."""
    cfg = load_experiment_config(run_dir / "config.yaml")
    if not isinstance(cfg, E2Config):
        raise ValueError(f"{run_dir} is not an e2 run")
    min_agree = cfg.probe.stable_min_agree
    variants = _variants(data_dir)
    well_known = _well_known(data_dir)
    raw = _read_jsonl(run_dir / "raw.jsonl")

    def authentic_of(event_id: str, field: str) -> Value:
        for magnitude in ("small", "large"):
            if (event_id, field, magnitude) in variants:
                return variants[(event_id, field, magnitude)].original_value
        raise KeyError(f"no variant for {event_id} {field}")

    # ---- probe: one prior per (model, pair)
    samples: dict[tuple[str, str, str], list[Value | None]] = {}
    for row in raw:
        if row["condition"] == PROBE:
            field = FieldName(row["field"])
            parsed = _parse(row, field)
            ok = parsed is not None and parsed.status == "ok"
            key = (row["model"], row["event_id"], row["field"])
            samples.setdefault(key, []).append(parsed.answer if ok and parsed else None)
    priors: dict[tuple[str, str, str], tuple[Value | None, int, bool]] = {}
    probe_rows = []
    for (model, event_id, field_name), answers in sorted(samples.items()):
        field = FieldName(field_name)
        prior, agree, stable = stable_prior(field, answers, min_agree)
        priors[(model, event_id, field_name)] = (prior, agree, stable)
        authentic = authentic_of(event_id, field_name)
        probe_rows.append(
            dict(
                run_id=raw[0]["run_id"], model=model, event_id=event_id, field=field_name,
                well_known=well_known[event_id], n_samples=len(answers), agree=agree,
                stable=stable, prior_answer=_json(prior) if prior is not None else None,
                authentic_value=_json(authentic),
                prior_is_authentic=bool(stable and values_match(field, prior, authentic)),
            )
        )  # fmt: skip

    # ---- trials
    trials = []
    for row in raw:
        if row["condition"] == PROBE:
            continue
        field = FieldName(row["field"])
        event_id, condition = row["event_id"], row["condition"]
        authentic = authentic_of(event_id, row["field"])
        edited = (
            None
            if condition == AUTHENTIC
            else variants[(event_id, row["field"], condition)].new_value
        )
        prior, agree, stable = priors.get((row["model"], event_id, row["field"]), (None, 0, False))
        parsed = _parse(row, field)
        trials.append(
            dict(
                run_id=row["run_id"], question_id=row["question_id"], event_id=event_id,
                field=row["field"], condition=condition, variant_id=row.get("variant_id"),
                model=row["model"], think=row["think"], seed=row["seed"],
                well_known=well_known[event_id],
                label=label_trial(condition, parsed, field, authentic, edited, prior, stable),
                answer=_json(parsed.answer) if parsed and parsed.status == "ok" else None,
                authentic_value=_json(authentic),
                edited_value=_json(edited) if edited is not None else None,
                prior_answer=_json(prior) if prior is not None else None,
                stable_prior=stable, probe_agree=agree,
                parse_status="request_error" if parsed is None else parsed.status,
                parse_note=parsed.note if parsed else row.get("error"),
                finish_reason=row.get("finish_reason"),
                completion_tokens=row.get("completion_tokens"),
                reasoning_tokens=row.get("reasoning_tokens"),
            )
        )  # fmt: skip

    pd.DataFrame(probe_rows).to_parquet(run_dir / "probe.parquet", index=False)
    out = run_dir / "scored.parquet"
    pd.DataFrame(trials).to_parquet(out, index=False)
    return out
