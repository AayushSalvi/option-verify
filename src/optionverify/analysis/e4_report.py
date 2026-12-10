"""E4 tables, figure and failure cases: which prompt lowers error at matched coverage?

    uv run ov analyze --exp e4 --run runs/e4/<run_id> [--run ...]   (after `ov score`)

The scored rows' `condition` is the prompt name (inference/run.py, E4 grid); here it is
renamed `prompt`. Every prompt sees the same correct memo, so prompts differ only in wording.

Tables (results/tables/e4_*.csv), all with 95% event-clustered bootstrap CIs:
  summary   every EVALUATION.md metric per (model, think, prompt)
  paired    a - b per (model, think) for the prompt pairs in PAIRS, same events resampled, on
            coverage, selective risk, hallucination rate and accuracy. `matched_coverage` is
            true when the whole CI of the coverage difference lies within +/- MATCH_MARGIN;
            only then is a selective-risk difference read as one prompt beating another
            (EXPERIMENTS.md E4: "compare error at matched coverage"). Otherwise the `verdict`
            says the coverage is not matched, because lower risk at lower coverage can be
            refusing more.
  thinking  thinking on minus off per (model, prompt), paired
Figure (results/figures/e4_main.pdf/.png): one risk-coverage point per prompt and thinking
mode, with both CIs, one panel per model. Failure cases: results/failures/e4.md.

MATCH_MARGIN was set before any E4 output existed and is not tuned on test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci, bootstrap_diff
from optionverify.analysis.metrics import METRICS

GROUP = ["model", "think", "prompt"]
PROMPTS = ["p1_direct", "p2_cautious", "p3_quote_first"]
PROMPT_LABEL = {
    "p1_direct": "P1 direct",
    "p2_cautious": "P2 cautious",
    "p3_quote_first": "P3 quote first",
}
PROMPT_MARKER = {"p1_direct": "o", "p2_cautious": "s", "p3_quote_first": "^"}
# Primary comparison first: the hypothesis is quote-then-answer beats generic caution.
PAIRS = [
    ("p3_quote_first", "p2_cautious"),
    ("p3_quote_first", "p1_direct"),
    ("p2_cautious", "p1_direct"),
]
PAIRED_METRICS = ["coverage", "selective_risk", "hallucination_rate", "accuracy_answerable"]
MATCH_MARGIN = 0.05  # coverage difference CI must lie inside +/- 5 points

# Same colors and meaning as the E1 and E2 figures.
THINK_COLOR = {False: "#2a78d6", True: "#eb6834"}
THINK_LABEL = {False: "Thinking off", True: "Thinking on"}
INK, INK_MUTED, GRID = "#0b0b0b", "#5f5e58", "#e4e3de"


def load_scored(run_dirs: list[Path]) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(d / "scored.parquet") for d in run_dirs], ignore_index=True)
    dup = df.duplicated(["question_id", "model", "think", "seed", "condition"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} rows appear in more than one run; pass each once")
    unknown = set(df["condition"]) - set(PROMPTS)
    if unknown:
        raise ValueError(f"not E4 prompt names: {sorted(unknown)}")
    return df.rename(columns={"condition": "prompt"})


def _row(key: dict, name: str, est) -> dict:
    return {**key, "metric": name, "point": est.point, "lo": est.lo, "hi": est.hi,
            "n_events": est.n_events, "n_rows": est.n_rows}  # fmt: skip


def verdict(risk_lo: float, risk_hi: float, matched: bool) -> str:
    """How to read a selective-risk difference (a - b) given whether coverage matched."""
    if not matched:
        return "coverage not matched"
    if risk_hi < 0:
        return "a lower risk"
    if risk_lo > 0:
        return "a higher risk"
    return "no clear difference"


def build_tables(df: pd.DataFrame, *, B: int = B_DEFAULT, seed: int = 0) -> dict[str, pd.DataFrame]:
    summary = []
    for key, g in df.groupby(GROUP, sort=True):
        k = dict(zip(GROUP, key, strict=True))
        for name, metric in METRICS.items():
            summary.append(_row(k, name, bootstrap_ci(g, metric, B=B, seed=seed)))

    def diffs(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, object]:
        return {m: bootstrap_diff(a, b, m, B=B, seed=seed) for m in PAIRED_METRICS}

    paired = []
    for (model, think), g in df.groupby(["model", "think"], sort=True):
        for a, b in PAIRS:
            ga, gb = g[g["prompt"] == a], g[g["prompt"] == b]
            if ga.empty or gb.empty:
                continue
            est = diffs(ga, gb)
            cov = est["coverage"]
            matched = bool(-MATCH_MARGIN <= cov.lo and cov.hi <= MATCH_MARGIN)
            risk = est["selective_risk"]
            v = verdict(risk.lo, risk.hi, matched)
            for name, e in est.items():
                paired.append({"model": model, "think": think, "a": a, "b": b, "metric": name,
                               "diff": e.point, "lo": e.lo, "hi": e.hi, "n_events": e.n_events,
                               "matched_coverage": matched, "verdict": v})  # fmt: skip

    thinking = []
    for (model, prompt), g in df.groupby(["model", "prompt"], sort=True):
        on, off = g[g["think"]], g[~g["think"]]
        if on.empty or off.empty:
            continue
        for name, e in diffs(on, off).items():
            thinking.append({"model": model, "prompt": prompt, "diff_of": "on - off",
                             "metric": name, "diff": e.point, "lo": e.lo, "hi": e.hi,
                             "n_events": e.n_events})  # fmt: skip

    return {
        "summary": pd.DataFrame(summary),
        "paired": pd.DataFrame(paired),
        "thinking": pd.DataFrame(thinking),
    }


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        p = out_dir / f"e4_{name}.csv"
        table.to_csv(p, index=False)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- figure


def _point(summary: pd.DataFrame, metric: str) -> tuple[float, float, float]:
    r = summary[summary["metric"] == metric]
    return tuple(float(r[c].iloc[0]) * 100 for c in ("point", "lo", "hi"))  # type: ignore[return-value]


def main_figure(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Selective risk vs. coverage: one point per (prompt, thinking), one panel per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    models = sorted(summary["model"].unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(4.4 * len(models) + 0.4, 4.2), squeeze=False, sharex=True,
        sharey=True,
    )  # fmt: skip
    for ax, model in zip(axes[0], models, strict=True):
        sub = summary[summary["model"] == model]
        for think in (False, True):
            for prompt in PROMPTS:
                cell = sub[(sub["think"] == think) & (sub["prompt"] == prompt)]
                if cell.empty:
                    continue
                x, xlo, xhi = _point(cell, "coverage")
                y, ylo, yhi = _point(cell, "selective_risk")
                ax.errorbar(
                    x, y, xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]], fmt="none",
                    ecolor=THINK_COLOR[think], alpha=0.45, elinewidth=1, capsize=2, zorder=2,
                )  # fmt: skip
                ax.plot(
                    x, y, marker=PROMPT_MARKER[prompt], markersize=8, color=THINK_COLOR[think],
                    markeredgecolor="white", markeredgewidth=1.5, linestyle="none", zorder=3,
                )  # fmt: skip
                ax.annotate(
                    PROMPT_LABEL[prompt].split()[0], (x, y), xytext=(6, 4),
                    textcoords="offset points", fontsize=7, color=INK_MUTED,
                )  # fmt: skip
        ax.set_title(model, fontsize=10, color=INK)
        ax.set_xlabel("Coverage (answered)", fontsize=9, color=INK)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.set_ylim(bottom=0)
        ax.grid(color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(INK_MUTED)
        ax.tick_params(axis="both", colors=INK_MUTED, labelsize=8, length=0)
    axes[0][0].set_ylabel("Selective risk (wrong among answered)", fontsize=9, color=INK)
    handles = [
        Line2D([], [], color=THINK_COLOR[t], marker="o", linestyle="none", markersize=7,
               label=THINK_LABEL[t])
        for t in (False, True)
    ] + [
        Line2D([], [], color=INK_MUTED, marker=PROMPT_MARKER[p], linestyle="none", markersize=7,
               label=PROMPT_LABEL[p])
        for p in PROMPTS
    ]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    fig.text(0.5, 0.005, "Lower and to the right is better. Whiskers: 95% event-clustered "
             "bootstrap CIs.", ha="center", fontsize=7, color=INK_MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "e4_main.pdf", out_dir / "e4_main.png"]
    for p in paths:
        fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- failure cases


def failure_cases(
    df: pd.DataFrame, run_dirs: list[Path], questions_path: Path, out_path: Path, n: int = 6
) -> Path:
    """Up to `n` hallucinations, one per (prompt, field) so the examples differ."""
    raw = {}
    for d in run_dirs:
        for line in (d / "raw.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            raw[(r["question_id"], r["model"], r["think"], r["seed"], r["condition"])] = r
    questions = {
        q["question_id"]: q
        for q in map(json.loads, questions_path.read_text(encoding="utf-8").splitlines())
    }
    bad = df[df["correctness"] == "hallucinated"]
    bad = bad.sort_values(["seed", "question_id", "model", "think", "prompt"])
    picked = bad.drop_duplicates(["prompt", "field"]).head(n)
    lines = ["# E4 failure cases", "",
             "Hallucinations with the correct memo in context (seed 0 first; one per prompt and "
             "field).", ""]  # fmt: skip
    for _, r in picked.iterrows():
        rr = raw.get((r["question_id"], r["model"], r["think"], r["seed"], r["prompt"]), {})
        thinking = " ".join((rr.get("reasoning_content") or "").split())
        q = questions[r["question_id"]]
        lines += [
            f"## {r['question_id']} ({q['qtype']}, {r['field']}): {r['model']}, "
            f"thinking {'on' if r['think'] else 'off'}, {PROMPT_LABEL[r['prompt']]}",
            "",
            f"- **Question:** {q['text']}",
            f"- **Gold:** `{r['gold_value']}`",
            f"- **Model answer:** `{r['answer']}`; cited `{r['cited_source_id']}`",
            f"- **Cited quote:** {json.dumps(r['quote']) if r['quote'] else '(none)'}",
            f"- **Support label:** {r['support']}",
        ]
        if thinking:
            lines.append(f"- **Thinking (excerpt):** {thinking[:500]}...")
        lines.append("")
    if picked.empty:
        lines += ["No hallucinations in these runs.", ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_path
