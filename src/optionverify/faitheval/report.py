"""FaithEval tables (`ov analyze --exp faitheval --run runs/faitheval/<run_id>`).

results/tables/faitheval_summary.csv   per (set, model, think), 95% CIs clustered by item:
    counterfactual  accuracy_answerable (follows the context over common knowledge),
                    hallucination_rate, over_abstention_rate, coverage, invalid_output_rate
    unanswerable    correct_abstention_rate, hallucination_rate (answered anyway), coverage,
                    invalid_output_rate
results/tables/faitheval_thinking.csv  thinking on minus off per (set, model), paired by item
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci, bootstrap_diff

SET_METRICS = {
    "counterfactual": ["accuracy_answerable", "hallucination_rate", "over_abstention_rate",
                       "coverage", "invalid_output_rate"],
    "unanswerable": ["correct_abstention_rate", "hallucination_rate", "coverage",
                     "invalid_output_rate"],
}  # fmt: skip


def build_tables(df: pd.DataFrame, *, B: int = B_DEFAULT, seed: int = 0) -> dict[str, pd.DataFrame]:
    summary, thinking = [], []
    for (set_, model, think), g in df.groupby(["set", "model", "think"], sort=True):
        for name in SET_METRICS[set_]:
            e = bootstrap_ci(g, name, B=B, seed=seed)
            summary.append({"set": set_, "model": model, "think": think, "metric": name,
                            "point": e.point, "lo": e.lo, "hi": e.hi, "n_items": e.n_events,
                            "n_rows": e.n_rows})  # fmt: skip
    for (set_, model), g in df.groupby(["set", "model"], sort=True):
        on, off = g[g["think"]], g[~g["think"]]
        if on.empty or off.empty:
            continue
        for name in SET_METRICS[set_]:
            e = bootstrap_diff(on, off, name, B=B, seed=seed)
            thinking.append({"set": set_, "model": model, "diff_of": "on - off", "metric": name,
                             "diff": e.point, "lo": e.lo, "hi": e.hi,
                             "n_items": e.n_events})  # fmt: skip
    return {"summary": pd.DataFrame(summary), "thinking": pd.DataFrame(thinking)}


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        p = out_dir / f"faitheval_{name}.csv"
        table.to_csv(p, index=False)
        paths.append(p)
    return paths
