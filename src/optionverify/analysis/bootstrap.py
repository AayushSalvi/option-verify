"""Event-clustered bootstrap (docs/EVALUATION.md section 4).

Events are the unit of analysis: questions, seeds and variants of one event are not
independent, so each resample draws events with replacement and carries every row of a drawn
event. Recompute the metric, repeat B times, take the 2.5 and 97.5 percentiles.

Because every metric is a ratio of per-event counts, the counts are summed once per event and
each resample is a weighted sum, so B = 10,000 runs in well under a second.

Paired differences use the SAME resampled events for both conditions, so the interval is for the
difference, not two separate intervals compared by eye.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from optionverify.analysis.metrics import METRICS, RatioMetric, event_counts

B_DEFAULT = 10_000


@dataclass(frozen=True)
class Estimate:
    point: float
    lo: float
    hi: float
    n_events: int
    n_rows: int

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.lo:.3f}, {self.hi:.3f}] (events={self.n_events})"


def _metric(metric: RatioMetric | str) -> RatioMetric:
    return METRICS[metric] if isinstance(metric, str) else metric


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _draw(n_events: int, B: int, seed: int) -> np.ndarray:
    """(B, n_events) indices of the events in each resample."""
    return np.random.default_rng(seed).integers(0, n_events, size=(B, n_events))


def _interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    valid = samples[~np.isnan(samples)]
    if valid.size == 0:
        return float("nan"), float("nan")
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(valid, [tail, 100 - tail])
    return float(lo), float(hi)


def bootstrap_ci(
    df: pd.DataFrame,
    metric: RatioMetric | str,
    *,
    B: int = B_DEFAULT,
    seed: int = 0,
    level: float = 0.95,
    cluster: str = "event_id",
) -> Estimate:
    m = _metric(metric)
    counts = event_counts(df, m, cluster)
    num, den = counts["num"].to_numpy(float), counts["den"].to_numpy(float)
    point = (
        float(_ratio(num.sum(keepdims=True), den.sum(keepdims=True))[0])
        if len(counts)
        else float("nan")
    )
    if len(counts) == 0:
        return Estimate(point, float("nan"), float("nan"), 0, len(df))
    idx = _draw(len(counts), B, seed)
    lo, hi = _interval(_ratio(num[idx].sum(axis=1), den[idx].sum(axis=1)), level)
    return Estimate(point, lo, hi, len(counts), len(df))


def bootstrap_diff(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric: RatioMetric | str,
    *,
    B: int = B_DEFAULT,
    seed: int = 0,
    level: float = 0.95,
    cluster: str = "event_id",
) -> Estimate:
    """metric(df_a) - metric(df_b) with a CI from the same event resamples.

    Events present in only one frame count as zero rows in the other; for matched conditions
    the event sets are identical."""
    m = _metric(metric)
    ca, cb = event_counts(df_a, m, cluster), event_counts(df_b, m, cluster)
    events = ca.index.union(cb.index)
    ca, cb = ca.reindex(events, fill_value=0), cb.reindex(events, fill_value=0)
    na, da = ca["num"].to_numpy(float), ca["den"].to_numpy(float)
    nb, db = cb["num"].to_numpy(float), cb["den"].to_numpy(float)
    point = float(
        _ratio(na.sum(keepdims=True), da.sum(keepdims=True))[0]
        - _ratio(nb.sum(keepdims=True), db.sum(keepdims=True))[0]
    )
    idx = _draw(len(events), B, seed)
    diffs = _ratio(na[idx].sum(1), da[idx].sum(1)) - _ratio(nb[idx].sum(1), db[idx].sum(1))
    lo, hi = _interval(diffs, level)
    return Estimate(point, lo, hi, len(events), len(df_a) + len(df_b))


def summarize(
    df: pd.DataFrame,
    by: list[str],
    metrics: list[str] | None = None,
    *,
    B: int = B_DEFAULT,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per (group, metric) with point estimate and 95% CI. Coverage is always included
    so an error metric is never reported without it."""
    names = list(metrics) if metrics else list(METRICS)
    if "coverage" not in names:
        names.insert(0, "coverage")
    rows = []
    for key, group in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for name in names:
            est = bootstrap_ci(group, name, B=B, seed=seed)
            rows.append(
                {**dict(zip(by, key, strict=True)), "metric": name, "point": est.point,
                 "lo": est.lo, "hi": est.hi, "n_events": est.n_events, "n_rows": est.n_rows}
            )  # fmt: skip
    return pd.DataFrame(rows)
