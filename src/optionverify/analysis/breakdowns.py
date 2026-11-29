"""Per-event-type breakdowns (EVALUATION.md section 4: exploratory, with subgroup sizes).

Event types come from data/events.csv. Subgroups are small (3-9 test events per type), so
every row carries n_events and n_rows and the CIs are wide; read these as exploratory.

  e1_by_event_type  per (model, think, condition, event_type)  -> `ov analyze --exp e1`
  e3_by_event_type  per (model, verifier, event_type), pooled over thinking and memo
                    condition like e3_by_model                 -> `ov e3-report`
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci
from optionverify.analysis.e3_metrics import E3_METRICS
from optionverify.analysis.metrics import METRICS

E1_METRICS = ["coverage", "hallucination_rate", "accuracy_answerable", "selective_risk"]
E3_BREAKDOWN_METRICS = ["coverage", "selective_risk", "errors_removed_rate",
                        "false_rejection_rate"]  # fmt: skip


def with_event_type(df: pd.DataFrame, data_dir: Path = Path("data")) -> pd.DataFrame:
    with (data_dir / "events.csv").open(newline="", encoding="utf-8") as f:
        types = {r["event_id"]: r["event_type"] for r in csv.DictReader(f)}
    missing = set(df["event_id"]) - set(types)
    if missing:
        raise ValueError(f"events not in events.csv: {sorted(missing)}")
    return df.assign(event_type=df["event_id"].map(types))


def _table(df: pd.DataFrame, by: list[str], metrics: dict, B: int, seed: int) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=True):
        k = dict(zip(by, key, strict=True))
        for name, metric in metrics.items():
            e = bootstrap_ci(g, metric, B=B, seed=seed)
            rows.append({**k, "metric": name, "point": e.point, "lo": e.lo, "hi": e.hi,
                         "n_events": e.n_events, "n_rows": e.n_rows})  # fmt: skip
    return pd.DataFrame(rows)


def e1_by_event_type(
    scored: pd.DataFrame, data_dir: Path = Path("data"), *, B: int = B_DEFAULT, seed: int = 0
) -> pd.DataFrame:
    df = with_event_type(scored, data_dir)
    metrics = {m: METRICS[m] for m in E1_METRICS}
    return _table(df, ["model", "think", "condition", "event_type"], metrics, B, seed)


def e3_by_event_type(
    verified: pd.DataFrame, data_dir: Path = Path("data"), *, B: int = B_DEFAULT, seed: int = 0
) -> pd.DataFrame:
    df = with_event_type(verified, data_dir)
    metrics = {m: {**METRICS, **E3_METRICS}[m] for m in E3_BREAKDOWN_METRICS}
    return _table(df, ["model", "verifier", "event_type"], metrics, B, seed)
