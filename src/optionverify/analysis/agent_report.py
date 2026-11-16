"""Agent vs. single-pass report: tool-use metrics, final-status mix, and the risk-coverage
comparison against a baseline run (E1 outputs), all with event-clustered CIs.

    uv run ov agent-report --agent runs/agent/<id> --baseline runs/e1/<id> \\
        --baseline-condition correct+4
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from optionverify.analysis import agent_metrics
from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci
from optionverify.analysis.risk_coverage import operating_points, paired_comparison


def load_baseline(
    path: Path, condition: str, model: str | None = None, think: bool | None = None
) -> pd.DataFrame:
    df = pd.read_parquet(path / "scored.parquet")
    df = df[df["condition"] == condition]
    if model is not None:
        df = df[df["model"] == model]
    if think is not None:
        df = df[df["think"] == think]
    return df


def build_report(
    agent: pd.DataFrame, baseline: pd.DataFrame | None, *, B: int = B_DEFAULT, seed: int = 0
) -> dict[str, pd.DataFrame]:
    agent = agent_metrics.add_tool_columns(agent)
    tool_rows = []
    for name, metric in agent_metrics.AGENT_METRICS.items():
        est = bootstrap_ci(agent, metric, B=B, seed=seed)
        tool_rows.append(
            {"metric": name, "point": est.point, "lo": est.lo, "hi": est.hi,
             "n_events": est.n_events}
        )  # fmt: skip
    tables = {
        "tool_use": pd.DataFrame(tool_rows),
        "status": agent_metrics.status_counts(agent).rename("n").reset_index(),
    }
    systems = {"agent": agent}
    if baseline is not None and len(baseline):
        systems["single_pass"] = baseline
        tables["paired_agent_minus_single_pass"] = paired_comparison(
            agent, baseline, B=B, seed=seed
        )
    tables["operating_points"] = operating_points(systems, B=B, seed=seed)
    return tables


def write_report(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        p = out_dir / f"agent_{name}.csv"
        table.to_csv(p, index=False)
        paths.append(p)
    return paths
