"""E3 tables: per-verifier effect on the same answers, with event-clustered CIs.

    uv run ov e3-report --run runs/e1/<run_id>   (after `ov verify` and `ov score`)

Tables (results/tables/e3_*.csv):
  summary         coverage, selective risk, errors removed/kept, false rejection per
                  (model, think, condition, verifier)
  operating       (coverage, selective risk) per verifier: the risk-coverage points
  paired_vs_v0    each verifier minus V0 on coverage and selective risk, same events resampled
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci, bootstrap_diff
from optionverify.analysis.e3_metrics import E3_METRICS
from optionverify.analysis.metrics import METRICS
from optionverify.analysis.risk_coverage import operating_points
from optionverify.scoring.verified import apply_verdicts

GROUP = ["model", "think", "condition", "verifier"]
SUMMARY_METRICS = {
    **{k: METRICS[k] for k in ("coverage", "selective_risk", "hallucination_rate",
                               "over_abstention_rate")},
    **E3_METRICS,
}  # fmt: skip


def load_verified(run_dir: Path) -> pd.DataFrame:
    return apply_verdicts(
        pd.read_parquet(run_dir / "scored.parquet"), pd.read_parquet(run_dir / "verdicts.parquet")
    )


def build_tables(
    verified: pd.DataFrame, *, B: int = B_DEFAULT, seed: int = 0
) -> dict[str, pd.DataFrame]:
    summary = []
    for key, g in verified.groupby(GROUP, sort=True):
        for name, metric in SUMMARY_METRICS.items():
            est = bootstrap_ci(g, metric, B=B, seed=seed)
            summary.append(
                {**dict(zip(GROUP, key, strict=True)), "metric": name, "point": est.point,
                 "lo": est.lo, "hi": est.hi, "n_events": est.n_events, "n_rows": est.n_rows}
            )  # fmt: skip
    operating = operating_points(
        {v: g for v, g in verified.groupby("verifier", sort=True)}, B=B, seed=seed
    ).rename(columns={"system": "verifier"})

    paired = []
    base = verified[verified["verifier"] == "v0"]
    for v in sorted(set(verified["verifier"]) - {"v0"}):
        other = verified[verified["verifier"] == v]
        for metric in ("coverage", "selective_risk"):
            est = bootstrap_diff(other, base, metric, B=B, seed=seed)
            paired.append(
                {"verifier": v, "vs": "v0", "metric": metric, "diff": est.point,
                 "lo": est.lo, "hi": est.hi}
            )  # fmt: skip
    return {
        "summary": pd.DataFrame(summary),
        "operating": operating,
        "paired_vs_v0": pd.DataFrame(paired),
    }


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        p = out_dir / f"e3_{name}.csv"
        table.to_csv(p, index=False)
        paths.append(p)
    return paths
