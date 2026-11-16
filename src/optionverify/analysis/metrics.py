"""All metrics from docs/EVALUATION.md section 3, computed from a scored.parquet frame.

Every metric here is a ratio of two counts (`num / den`), which is what makes the
event-clustered bootstrap cheap: counts are summed per event once, then resampled.

Definitions (N = all requested fields = all rows, A = answered = valid, non-UNKNOWN):
coverage = A / N; selective risk = hallucinated / A; hallucination rate = hallucinated / N;
accuracy = correct / answerable; correct abstention = correct_abstain / unanswerable;
over-abstention = over_abstain / answerable; unsupported = unsupported / A (rows with
documents only); invalid output = (invalid_json + truncated) / N.

Always report coverage next to any error metric. E2 and E3 metrics are added with those phases.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from optionverify.schemas import CorrectnessLabel as C
from optionverify.schemas import SupportLabel as S

Mask = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class RatioMetric:
    name: str
    num: Mask
    den: Mask


def _is(label: C) -> Mask:
    return lambda df: df["correctness"] == label.value


def _answered(df: pd.DataFrame) -> pd.Series:
    return df["correctness"].isin([C.CORRECT.value, C.HALLUCINATED.value])


def _all(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)


def _answerable(df: pd.DataFrame) -> pd.Series:
    return df["answerable"].astype(bool)


def _unanswerable(df: pd.DataFrame) -> pd.Series:
    return ~df["answerable"].astype(bool)


def _with_support_label(df: pd.DataFrame) -> pd.Series:
    return df["support"].isin([S.SUPPORTED.value, S.UNSUPPORTED.value])


METRICS: dict[str, RatioMetric] = {
    m.name: m
    for m in [
        RatioMetric("coverage", _answered, _all),
        RatioMetric("selective_risk", _is(C.HALLUCINATED), _answered),
        RatioMetric("hallucination_rate", _is(C.HALLUCINATED), _all),
        RatioMetric("accuracy_answerable", _is(C.CORRECT), _answerable),
        RatioMetric("correct_abstention_rate", _is(C.CORRECT_ABSTAIN), _unanswerable),
        RatioMetric("over_abstention_rate", _is(C.OVER_ABSTAIN), _answerable),
        RatioMetric(
            "unsupported_rate",
            lambda df: df["support"] == S.UNSUPPORTED.value,
            _with_support_label,
        ),
        RatioMetric(
            "invalid_output_rate",
            lambda df: df["correctness"].isin([C.INVALID_JSON.value, C.TRUNCATED.value]),
            _all,
        ),
    ]
}


def event_counts(df: pd.DataFrame, metric: RatioMetric, cluster: str = "event_id") -> pd.DataFrame:
    """Per-cluster numerator and denominator counts (one row per event).

    Boolean masks count rows (the numerator only counts rows also in the denominator);
    numeric columns are summed, for count-valued metrics such as tool calls per question."""
    num, den = metric.num(df), metric.den(df)
    if num.dtype == bool:
        num = num & den.astype(bool)
    counts = pd.DataFrame(
        {cluster: df[cluster], "num": num.astype(float), "den": den.astype(float)}
    )
    return counts.groupby(cluster, sort=True).sum()


def compute(df: pd.DataFrame, metric: RatioMetric | str) -> float:
    """Point estimate on the whole frame; NaN when the denominator is empty."""
    if isinstance(metric, str):
        metric = METRICS[metric]
    counts = event_counts(df, metric)
    den = counts["den"].sum()
    return float(counts["num"].sum() / den) if den else float("nan")


def all_metrics(df: pd.DataFrame) -> dict[str, float]:
    return {name: compute(df, m) for name, m in METRICS.items()}
