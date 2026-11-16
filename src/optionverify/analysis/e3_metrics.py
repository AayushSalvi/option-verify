"""E3 metrics from a verified frame (scoring/verified.py): what verification did to the same
answers. All are ratios of per-event counts, so the clustered bootstrap applies unchanged.

- errors_removed_rate   hallucinations withheld / hallucinations before verification
- errors_kept_rate      hallucinations still asserted / hallucinations before verification
- false_rejection_rate  correct answers withheld / correct answers before verification
Coverage, selective risk and the rest come from analysis.metrics on the post-verification
`correctness` column. An error metric is only a win if coverage did not collapse.
"""

from __future__ import annotations

import pandas as pd

from optionverify.analysis.metrics import RatioMetric
from optionverify.schemas import CorrectnessLabel as C


def _bad(df: pd.DataFrame) -> pd.Series:
    return df["correctness_before"] == C.HALLUCINATED.value


def _good(df: pd.DataFrame) -> pd.Series:
    return df["correctness_before"] == C.CORRECT.value


E3_METRICS: dict[str, RatioMetric] = {
    m.name: m
    for m in [
        RatioMetric("errors_removed_rate", lambda d: _bad(d) & d["withheld"], _bad),
        RatioMetric("errors_kept_rate", lambda d: _bad(d) & ~d["withheld"], _bad),
        RatioMetric("false_rejection_rate", lambda d: _good(d) & d["withheld"], _good),
    ]
}
