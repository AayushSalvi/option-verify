"""E1 tables, main figure and failure cases (docs/EVALUATION.md sections 3-6).

    uv run ov analyze --exp e1 --run runs/e1/<run_id> [--run ...]   (after `ov score`)

Tables (results/tables/e1_*.csv), all with 95% event-clustered bootstrap CIs:
  summary      every EVALUATION.md metric per (model, think, condition)
  thinking     thinking on minus off per (model, condition), paired over the same events
  distractors  correct+4 minus correct per (model, think), paired
  by_qtype     accuracy and hallucination per qtype (exploratory; subgroup sizes included).
               Closed-book unanswerable rows are here on their own: a model could know a
               closing price from memory, so read them apart from the memo conditions.
Figure (results/figures/e1_main.pdf/.png): hallucination rate and coverage by evidence level,
thinking off vs. on, one column per model. Failure cases: results/failures/e1.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci, bootstrap_diff
from optionverify.analysis.metrics import METRICS

GROUP = ["model", "think", "condition"]
CONDITIONS = ["none", "correct", "correct+4"]
CONDITION_LABEL = {
    "none": "No memo",
    "correct": "Correct memo",
    "correct+4": "Memo + 4 look-alikes",
}

# Categorical slots 1-2 of the dataviz reference palette (validated: CVD dE 24.7, normal 33.6).
THINK_COLOR = {False: "#2a78d6", True: "#eb6834"}
THINK_LABEL = {False: "Thinking off", True: "Thinking on"}
INK, INK_MUTED, GRID = "#0b0b0b", "#5f5e58", "#e4e3de"


def load_scored(run_dirs: list[Path]) -> pd.DataFrame:
    frames = [pd.read_parquet(d / "scored.parquet") for d in run_dirs]
    df = pd.concat(frames, ignore_index=True)
    dup = df.duplicated(["question_id", "model", "think", "seed", "condition"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} rows appear in more than one run; pass each once")
    return df


def _row(key: dict, name: str, est) -> dict:
    return {**key, "metric": name, "point": est.point, "lo": est.lo, "hi": est.hi,
            "n_events": est.n_events, "n_rows": est.n_rows}  # fmt: skip


def build_tables(df: pd.DataFrame, *, B: int = B_DEFAULT, seed: int = 0) -> dict[str, pd.DataFrame]:
    summary = []
    for key, g in df.groupby(GROUP, sort=True):
        k = dict(zip(GROUP, key, strict=True))
        for name, metric in METRICS.items():
            summary.append(_row(k, name, bootstrap_ci(g, metric, B=B, seed=seed)))

    def paired(a: pd.DataFrame, b: pd.DataFrame, key: dict) -> list[dict]:
        out = []
        for name in ("hallucination_rate", "coverage", "accuracy_answerable", "selective_risk"):
            est = bootstrap_diff(a, b, name, B=B, seed=seed)
            out.append({**key, "metric": name, "diff": est.point, "lo": est.lo, "hi": est.hi,
                        "n_events": est.n_events})  # fmt: skip
        return out

    thinking, distractors = [], []
    for (model, cond), g in df.groupby(["model", "condition"], sort=True):
        on, off = g[g["think"]], g[~g["think"]]
        if len(on) and len(off):
            thinking += paired(on, off, {"model": model, "condition": cond, "diff_of": "on - off"})
    for (model, think), g in df.groupby(["model", "think"], sort=True):
        plus, corr = g[g["condition"] == "correct+4"], g[g["condition"] == "correct"]
        if len(plus) and len(corr):
            distractors += paired(
                plus, corr, {"model": model, "think": think, "diff_of": "correct+4 - correct"}
            )

    by_qtype = []
    for key, g in df.groupby([*GROUP, "qtype"], sort=True):
        k = dict(zip([*GROUP, "qtype"], key, strict=True))
        names = ["correct_abstention_rate"] if k["qtype"] == "unanswerable" else [
            "accuracy_answerable", "hallucination_rate", "over_abstention_rate"]  # fmt: skip
        for name in names:
            by_qtype.append(_row(k, name, bootstrap_ci(g, METRICS[name], B=B, seed=seed)))

    return {
        "summary": pd.DataFrame(summary),
        "thinking": pd.DataFrame(thinking),
        "distractors": pd.DataFrame(distractors),
        "by_qtype": pd.DataFrame(by_qtype),
    }


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        p = out_dir / f"e1_{name}.csv"
        table.to_csv(p, index=False)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- figure


def main_figure(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Grouped bars: rows = hallucination rate, coverage; columns = models."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(summary["model"].unique())
    panels = [("hallucination_rate", "Hallucination rate"), ("coverage", "Coverage (answered)")]
    fig, axes = plt.subplots(
        len(panels), len(models), figsize=(3.6 * len(models) + 0.6, 5.6), squeeze=False,
        sharey="row",
    )  # fmt: skip
    width = 0.36
    for col, model in enumerate(models):
        for row, (metric, title) in enumerate(panels):
            ax = axes[row][col]
            sub = summary[(summary["model"] == model) & (summary["metric"] == metric)]
            for j, think in enumerate((False, True)):
                xs, ys, lo, hi = [], [], [], []
                for i, cond in enumerate(CONDITIONS):
                    r = sub[(sub["condition"] == cond) & (sub["think"] == think)]
                    if r.empty:
                        continue
                    p = float(r["point"].iloc[0]) * 100
                    xs.append(i + (j - 0.5) * (width + 0.02))
                    ys.append(p)
                    lo.append(p - float(r["lo"].iloc[0]) * 100)
                    hi.append(float(r["hi"].iloc[0]) * 100 - p)
                ax.bar(xs, ys, width=width, color=THINK_COLOR[think], label=THINK_LABEL[think],
                       zorder=2)  # fmt: skip
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK_MUTED, elinewidth=1,
                            capsize=2.5, zorder=3)  # fmt: skip
            ax.set_xticks(range(len(CONDITIONS)))
            ax.set_xticklabels([CONDITION_LABEL[c] for c in CONDITIONS], fontsize=8, color=INK)
            ax.set_ylim(0, 100)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
            ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(INK_MUTED)
            ax.tick_params(axis="both", colors=INK_MUTED, labelsize=8, length=0)
            if col == 0:
                ax.set_ylabel(title, fontsize=9, color=INK)
            if row == 0:
                ax.set_title(model, fontsize=10, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    fig.text(0.5, 0.005, "Bars: point estimate. Whiskers: 95% event-clustered bootstrap CI.",
             ha="center", fontsize=7, color=INK_MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "e1_main.pdf", out_dir / "e1_main.png"]
    for p in paths:
        fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- failure cases


def failure_cases(
    df: pd.DataFrame, run_dirs: list[Path], questions_path: Path, out_path: Path, n: int = 5
) -> Path:
    """Up to `n` hallucinations with the memo in context, one per (field, condition) so the
    examples differ. Shows question, answer, gold, cited quote and a thinking excerpt."""
    raw = {}
    for d in run_dirs:
        for line in (d / "raw.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            raw[(r["question_id"], r["model"], r["think"], r["seed"], r["condition"])] = r
    questions = {
        q["question_id"]: q
        for q in map(json.loads, questions_path.read_text(encoding="utf-8").splitlines())
    }
    bad = df[(df["correctness"] == "hallucinated") & (df["condition"] != "none")]
    bad = bad.sort_values(["seed", "question_id", "model", "think", "condition"])
    picked = bad.drop_duplicates(["field", "condition"]).head(n)
    lines = ["# E1 failure cases", "",
             "Hallucinations with the memo in context (seed 0 first; one per field and condition).",
             ""]  # fmt: skip
    for _, r in picked.iterrows():
        rr = raw.get((r["question_id"], r["model"], r["think"], r["seed"], r["condition"]), {})
        thinking = " ".join((rr.get("reasoning_content") or "").split())
        q = questions[r["question_id"]]
        lines += [
            f"## {r['question_id']} ({q['qtype']}, {r['field']}): {r['model']}, "
            f"thinking {'on' if r['think'] else 'off'}, {CONDITION_LABEL[r['condition']]}",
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_path
