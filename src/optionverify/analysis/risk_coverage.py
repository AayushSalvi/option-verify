"""Risk-coverage operating points (selective risk vs. coverage). Used by the agent comparison,
E3 and E4.

An operating point is one (coverage, selective risk) pair with event-clustered 95% CIs. Plot or
tabulate several systems side by side; a system only "wins" if its risk is lower at similar
coverage. Threshold curves for E3 build on the same points.
"""

from __future__ import annotations

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci, bootstrap_diff


def operating_points(
    systems: dict[str, pd.DataFrame], *, B: int = B_DEFAULT, seed: int = 0
) -> pd.DataFrame:
    rows = []
    for name, df in systems.items():
        cov = bootstrap_ci(df, "coverage", B=B, seed=seed)
        risk = bootstrap_ci(df, "selective_risk", B=B, seed=seed)
        rows.append(
            {
                "system": name,
                "coverage": cov.point, "coverage_lo": cov.lo, "coverage_hi": cov.hi,
                "selective_risk": risk.point, "risk_lo": risk.lo, "risk_hi": risk.hi,
                "n_events": risk.n_events, "n_rows": risk.n_rows,
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def paired_comparison(
    a: pd.DataFrame, b: pd.DataFrame, *, B: int = B_DEFAULT, seed: int = 0
) -> pd.DataFrame:
    """a minus b on coverage and selective risk, with CIs from the same event resamples.
    Read the two rows together: a lower risk with much lower coverage is just refusing more."""
    rows = []
    for metric in ("coverage", "selective_risk", "hallucination_rate", "accuracy_answerable"):
        est = bootstrap_diff(a, b, metric, B=B, seed=seed)
        rows.append({"metric": metric, "diff": est.point, "lo": est.lo, "hi": est.hi})
    return pd.DataFrame(rows)
