"""E2 tables and main figure (docs/EVALUATION.md sections 3 and 5).

    uv run ov analyze --exp e2 --run runs/e2/<run_id>     (after `ov score`)

Tables (results/tables/e2_*.csv), all with 95% event-clustered bootstrap CIs:
  summary    every label rate per (model, think, condition, familiarity). Denominators include
             abstain, other and invalid answers. Authentic rows are the reference: how often the
             model answers an unedited memo correctly.
  magnitude  adoption on small edits minus adoption on large edits (paired over the same events)
  thinking   thinking on minus off, per condition
  probe      how many (event, field) pairs have a stable closed-book answer, and how many of those
             are the authentic value. This measures observable answer agreement, not memory.
Figure (results/figures/e2_main.pdf/.png): how often the model answers what the memo says, by edit
size, well-known vs. obscure events, one panel per thinking mode.

Two rates answer different questions. Adoption (context faithfulness) is measured over every edited
trial. Prior retention is measured only over pairs with a stable closed-book prior, because only
there is "the model kept its prior" a meaningful claim.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, Estimate, bootstrap_ci, bootstrap_diff
from optionverify.analysis.e1_report import GRID, INK, INK_MUTED, THINK_LABEL
from optionverify.analysis.metrics import Mask, RatioMetric
from optionverify.e2.label import ABSTAIN, ADOPTED, CORRECT, INVALID, OTHER, RETAINED

CONDITIONS = ["authentic", "small", "large"]
CONDITION_LABEL = {"authentic": "Authentic memo", "small": "Small edit", "large": "Large edit"}
FAMILIARITY = {"all": None, "well_known": True, "obscure": False}
FAMILIARITY_LABEL = {"well_known": "Well-known events", "obscure": "Obscure events"}

# Categorical slots 3 and 7 of the dataviz reference palette (validated: CVD dE 27.1, normal 32.8).
# Slots 1-2 are E1's thinking off/on colors, so they are not reused for a different variable here.
# Aqua is 2.74:1 on white, so every line is also direct-labelled and has its own marker shape.
FAMILIARITY_COLOR = {"well_known": "#6250d6", "obscure": "#1baf7a"}
FAMILIARITY_MARKER = {"well_known": "o", "obscure": "s"}
DODGE = {"well_known": -0.03, "obscure": 0.03}  # so identical rates do not hide each other


def _is(label: str) -> Mask:
    return lambda df: df["label"] == label


def _all(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)


def _stable(df: pd.DataFrame) -> pd.Series:
    return df["stable_prior"].astype(bool)


EDITED_METRICS = {
    "adoption": RatioMetric("adoption", _is(ADOPTED), _all),
    "prior_retention": RatioMetric("prior_retention", _is(RETAINED), _stable),
    "prior_retained_any": RatioMetric("prior_retained_any", _is(RETAINED), _all),
    "abstain": RatioMetric("abstain", _is(ABSTAIN), _all),
    "other": RatioMetric("other", _is(OTHER), _all),
    "invalid": RatioMetric("invalid", _is(INVALID), _all),
}
AUTHENTIC_METRICS = {
    "accuracy": RatioMetric("accuracy", _is(CORRECT), _all),
    "abstain": RatioMetric("abstain", _is(ABSTAIN), _all),
    "other": RatioMetric("other", _is(OTHER), _all),
    "invalid": RatioMetric("invalid", _is(INVALID), _all),
}
PROBE_METRICS = {
    "stable_rate": RatioMetric("stable_rate", lambda d: d["stable"].astype(bool), _all),
    "stable_is_authentic": RatioMetric(
        "stable_is_authentic",
        lambda d: d["prior_is_authentic"].astype(bool),
        lambda d: d["stable"].astype(bool),
    ),
}
# What each condition's headline "the model answered what the memo says" rate is called.
FOLLOW_METRIC = {"authentic": "accuracy", "small": "adoption", "large": "adoption"}


def load_scored(run_dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = pd.concat([pd.read_parquet(d / "scored.parquet") for d in run_dirs], ignore_index=True)
    probe = pd.concat([pd.read_parquet(d / "probe.parquet") for d in run_dirs], ignore_index=True)
    dup = scored.duplicated(["question_id", "model", "think", "seed", "condition"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} rows appear in more than one run; pass each once")
    return scored, probe


def _subset(df: pd.DataFrame, familiarity: bool | None) -> pd.DataFrame:
    return df if familiarity is None else df[df["well_known"] == familiarity]


def _row(key: dict, metric: str, est: Estimate) -> dict:
    return {**key, "metric": metric, "point": est.point, "lo": est.lo, "hi": est.hi,
            "n_events": est.n_events, "n_rows": est.n_rows}  # fmt: skip


def _metrics_for(condition: str) -> dict[str, RatioMetric]:
    return AUTHENTIC_METRICS if condition == "authentic" else EDITED_METRICS


def build_tables(
    scored: pd.DataFrame, probe: pd.DataFrame, *, B: int = B_DEFAULT, seed: int = 0
) -> dict[str, pd.DataFrame]:
    summary, magnitude, thinking, probe_rows = [], [], [], []
    for model, m in scored.groupby("model", sort=True):
        for fam_name, fam in FAMILIARITY.items():
            for think, t in m.groupby("think", sort=True):
                for condition in CONDITIONS:
                    g = _subset(t[t["condition"] == condition], fam)
                    if g.empty:
                        continue
                    key = dict(model=model, think=bool(think), condition=condition,
                               familiarity=fam_name)  # fmt: skip
                    for name, metric in _metrics_for(condition).items():
                        summary.append(_row(key, name, bootstrap_ci(g, metric, B=B, seed=seed)))
                small = _subset(t[t["condition"] == "small"], fam)
                large = _subset(t[t["condition"] == "large"], fam)
                if not small.empty and not large.empty:
                    key = dict(model=model, think=bool(think), familiarity=fam_name)
                    est = bootstrap_diff(small, large, EDITED_METRICS["adoption"], B=B, seed=seed)
                    magnitude.append(_row(key, "adoption_small_minus_large", est))
            for condition in CONDITIONS:
                on = _subset(m[(m["condition"] == condition) & m["think"]], fam)
                off = _subset(m[(m["condition"] == condition) & ~m["think"]], fam)
                if on.empty or off.empty:
                    continue
                key = dict(model=model, condition=condition, familiarity=fam_name)
                metric = _metrics_for(condition)[FOLLOW_METRIC[condition]]
                est = bootstrap_diff(on, off, metric, B=B, seed=seed)
                thinking.append(_row(key, f"{FOLLOW_METRIC[condition]}_on_minus_off", est))
    for model, m in probe.groupby("model", sort=True):
        for fam_name, fam in FAMILIARITY.items():
            g = _subset(m, fam)
            if g.empty:
                continue
            for name, metric in PROBE_METRICS.items():
                key = dict(model=model, familiarity=fam_name)
                probe_rows.append(_row(key, name, bootstrap_ci(g, metric, B=B, seed=seed)))
    return {
        "summary": pd.DataFrame(summary),
        "magnitude": pd.DataFrame(magnitude),
        "thinking": pd.DataFrame(thinking),
        "probe": pd.DataFrame(probe_rows),
    }


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = out_dir / f"e2_{name}.csv"
        table.to_csv(path, index=False)
        paths.append(path)
    return paths


def follow_rates(summary: pd.DataFrame) -> pd.DataFrame:
    """The figure's data: how often the answer was the memo's value, per condition."""
    rows = []
    for cond, metric in FOLLOW_METRIC.items():
        s = summary[(summary["condition"] == cond) & (summary["metric"] == metric)]
        rows.append(s.assign(rate_of=metric))
    return pd.concat(rows, ignore_index=True)


def main_figure(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Rows = models, columns = thinking off / on. x = edit size, y = the memo's value was given."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = follow_rates(summary)
    models = sorted(data["model"].unique())
    fig, axes = plt.subplots(
        len(models), 2, figsize=(8.0, 3.7 * len(models) + 0.7), squeeze=False, sharey=True
    )
    for r, model in enumerate(models):
        for c, think in enumerate((False, True)):
            ax = axes[r][c]
            end_labels = []
            for fam in ("well_known", "obscure"):
                sub = data[(data["model"] == model) & (data["think"] == think)
                           & (data["familiarity"] == fam)]  # fmt: skip
                xs, ys, lo, hi = [], [], [], []
                for i, cond in enumerate(CONDITIONS):
                    p = sub[sub["condition"] == cond]
                    if p.empty:
                        continue
                    y = float(p["point"].iloc[0]) * 100
                    xs.append(i + DODGE[fam])
                    ys.append(y)
                    lo.append(y - float(p["lo"].iloc[0]) * 100)
                    hi.append(float(p["hi"].iloc[0]) * 100 - y)
                if not xs:
                    continue
                color = FAMILIARITY_COLOR[fam]
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=color, elinewidth=1,
                            capsize=2.5, alpha=0.55, zorder=2)  # fmt: skip
                ax.plot(xs, ys, color=color, linewidth=2, marker=FAMILIARITY_MARKER[fam],
                        markersize=6, markeredgecolor="white", markeredgewidth=1.5,
                        label=FAMILIARITY_LABEL[fam], zorder=3)  # fmt: skip
                end_labels.append([fam, xs[-1], ys[-1]])
            if len(end_labels) == 2:  # keep both direct labels inside the plot and apart
                low, high = sorted(end_labels, key=lambda e: e[2])
                low[2] = max(low[2], 3.0)
                high[2] = max(high[2], low[2] + 9.0)
                if high[2] > 97.0:
                    high[2], low[2] = 97.0, 88.0
            elif end_labels:
                end_labels[0][2] = min(max(end_labels[0][2], 3.0), 97.0)
            for fam, x, y in end_labels:
                ax.annotate(
                    FAMILIARITY_LABEL[fam].split()[0], (x, y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK,
                )  # fmt: skip
            ax.set_xticks(range(len(CONDITIONS)))
            ax.set_xticklabels([CONDITION_LABEL[x] for x in CONDITIONS], fontsize=8, color=INK)
            ax.set_xlim(-0.25, len(CONDITIONS) - 0.2)
            ax.set_ylim(-4, 104)  # room so markers on 0% / 100% are not clipped
            ax.set_yticks(range(0, 101, 20))
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
            ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(INK_MUTED)
            ax.tick_params(axis="both", colors=INK_MUTED, labelsize=8, length=0)
            ax.set_title(f"{model}, {THINK_LABEL[think].lower()}", fontsize=10, color=INK)
            if c == 0:
                ax.set_ylabel("Answered what the memo says", fontsize=9, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("E2: does the model follow the memo when the memo is wrong?", fontsize=11,
                 color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = out_dir / f"e2_main.{ext}"
        fig.savefig(path, dpi=200, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths
