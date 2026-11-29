"""E3 tables: per-verifier effect on the same answers, with event-clustered CIs.

    uv run ov e3-report --run runs/e1/<run_id>   (after `ov verify` and `ov score`)

Tables (results/tables/e3_*.csv):
  summary         coverage, selective risk, errors removed/kept, false rejection per
                  (model, think, condition, verifier)
  by_model        the same metrics per (model, verifier), pooled over thinking and condition
  operating       (coverage, selective risk) per verifier: the risk-coverage points
  paired_vs_v0    each verifier minus V0 on coverage and selective risk, same events resampled
  curve           (coverage, selective risk) per model for V0, V2 and V1 at each quote-match
                  threshold: V1 re-runs on the cached answers, nothing is regenerated. The
                  frozen operating threshold (configs/e3.yaml) is marked; the sweep only shows
                  the trade-off, it was not used to pick the threshold.
Figure: results/figures/e3_risk_coverage.pdf/.png.
Failure cases (results/failures/e3.md): wrong answers V2 kept, correct answers V2 withheld, and
correct answers V1 withheld that V2 kept, each with both checkers' reasons.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci, bootstrap_diff
from optionverify.analysis.e3_metrics import E3_METRICS
from optionverify.analysis.metrics import METRICS
from optionverify.analysis.risk_coverage import operating_points
from optionverify.parsing.parse_output import parse_output
from optionverify.schemas import ContextItem, Question
from optionverify.scoring.verified import apply_verdicts
from optionverify.verify.quote_check import quote_check
from optionverify.verify.run import KEY

THRESHOLDS = [50, 60, 70, 80, 85, 90, 95, 100]
SYSTEM_COLOR = {"v0": "#5f5e58", "v1": "#6250d6", "v2": "#008300"}  # validated pair: v1, v2
SYSTEM_LABEL = {"v0": "V0 no checker", "v1": "V1 quote check", "v2": "V2 typed check"}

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
    by_model = []
    for (model, ver), g in verified.groupby(["model", "verifier"], sort=True):
        for name, metric in SUMMARY_METRICS.items():
            est = bootstrap_ci(g, metric, B=B, seed=seed)
            by_model.append(
                {"model": model, "verifier": ver, "metric": name, "point": est.point,
                 "lo": est.lo, "hi": est.hi, "n_events": est.n_events, "n_rows": est.n_rows}
            )  # fmt: skip
    return {
        "summary": pd.DataFrame(summary),
        "by_model": pd.DataFrame(by_model),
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


# --------------------------------------------------------------------------- risk-coverage curve


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def v1_threshold_verdicts(
    run_dir: Path, thresholds: list[float], conditions: list[str], data_dir: Path = Path("data")
) -> pd.DataFrame:
    """V1 verdicts at each threshold on the cached E1 answers (verifier name `v1@<t>`)."""
    exp = run_dir.parent.name
    questions = {
        r["question_id"]: Question.model_validate(r)
        for r in _jsonl(data_dir / "questions" / "questions.jsonl")
    }
    contexts = {
        (r["question_id"], r["condition"]): [ContextItem.model_validate(i) for i in r["items"]]
        for r in _jsonl(data_dir / "contexts" / f"{exp}.jsonl")
    }
    rows = []
    for raw in _jsonl(run_dir / "raw.jsonl"):
        if raw["condition"] not in conditions:
            continue
        q = questions[raw["question_id"]]
        ctx = contexts[(raw["question_id"], raw["condition"])]
        parsed = (
            None
            if raw.get("error")
            else parse_output(raw.get("content"), raw.get("finish_reason"), q.field)
        )
        base = {k: raw[k] for k in KEY}
        for t in thresholds:
            if parsed is None or parsed.status != "ok":
                keep = True  # nothing asserted, nothing to withhold (same rule as ov verify)
            else:
                keep = quote_check(
                    parsed.answer,
                    parsed.source_id,
                    parsed.quote,
                    ctx,
                    field=q.field,
                    threshold=float(t),
                    question=q.text,
                ).keep
            rows.append({**base, "verifier": f"v1@{t:g}", "keep": keep})
    return pd.DataFrame(rows)


def build_curve(
    run_dir: Path,
    verified: pd.DataFrame,
    *,
    operating_threshold: float,
    thresholds: list[float] = THRESHOLDS,
    conditions: tuple[str, ...] = ("correct", "correct+4"),
    data_dir: Path = Path("data"),
    B: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    scored = pd.read_parquet(run_dir / "scored.parquet")
    sweep = apply_verdicts(
        scored, v1_threshold_verdicts(run_dir, thresholds, list(conditions), data_dir)
    )
    frames = [verified[verified["verifier"].isin(["v0", "v2"])], sweep]
    rows = []
    for (model, ver), g in pd.concat(frames, ignore_index=True).groupby(["model", "verifier"]):
        cov = bootstrap_ci(g, "coverage", B=B, seed=seed)
        risk = bootstrap_ci(g, "selective_risk", B=B, seed=seed)
        system, _, t = ver.partition("@")
        rows.append(
            {
                "model": model,
                "system": system,
                "threshold": float(t) if t else None,
                "operating": (not t) or float(t) == operating_threshold,
                "coverage": cov.point,
                "coverage_lo": cov.lo,
                "coverage_hi": cov.hi,
                "selective_risk": risk.point,
                "risk_lo": risk.lo,
                "risk_hi": risk.hi,
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "system", "threshold"], na_position="first")


def risk_coverage_figure(curve: pd.DataFrame, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#5f5e58", "#e4e3de"
    models = sorted(curve["model"].unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(4.4 * len(models), 4.0), squeeze=False, sharey=True
    )
    for ax, model in zip(axes[0], models, strict=True):
        sub = curve[curve["model"] == model]
        v1 = sub[sub["system"] == "v1"].sort_values("threshold")
        ax.plot(
            v1["coverage"] * 100,
            v1["selective_risk"] * 100,
            color=SYSTEM_COLOR["v1"],
            linewidth=2,
            marker="o",
            markersize=5,
            zorder=3,
            label=SYSTEM_LABEL["v1"],
        )
        op = v1[v1["operating"]]
        ax.scatter(
            op["coverage"] * 100,
            op["selective_risk"] * 100,
            s=90,
            facecolor="white",
            edgecolor=SYSTEM_COLOR["v1"],
            linewidth=2,
            zorder=4,
        )
        for _, r in v1.iloc[[0, -1]].iterrows():
            ax.annotate(
                f"t={r['threshold']:g}",
                (r["coverage"] * 100, r["selective_risk"] * 100),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=7,
                color=muted,
            )
        for system, marker in (("v0", "s"), ("v2", "D")):
            r = sub[sub["system"] == system]
            if r.empty:
                continue
            r = r.iloc[0]
            x, y = r["coverage"] * 100, r["selective_risk"] * 100
            ax.errorbar(
                [x],
                [y],
                xerr=[[x - r["coverage_lo"] * 100], [r["coverage_hi"] * 100 - x]],
                yerr=[[y - r["risk_lo"] * 100], [r["risk_hi"] * 100 - y]],
                fmt=marker,
                color=SYSTEM_COLOR[system],
                markersize=8,
                elinewidth=1,
                capsize=2.5,
                zorder=5,
                label=SYSTEM_LABEL[system],
            )
            ax.annotate(
                SYSTEM_LABEL[system].split(" ")[0],
                (x, y),
                textcoords="offset points",
                xytext=(7, 7),
                fontsize=8,
                color=ink,
            )
        ax.set_title(model, fontsize=10, color=ink)
        ax.set_xlabel("Coverage (questions answered)", fontsize=9, color=ink)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.grid(color=grid, linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted, labelsize=8, length=0)
    axes[0][0].set_ylabel("Selective risk (wrong among answered)", fontsize=9, color=ink)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.text(
        0.5,
        0.01,
        "Lower right is better. V1 points sweep the quote-match threshold; the "
        "ringed point is the frozen threshold. Whiskers: 95% event-clustered CI.",
        ha="center",
        fontsize=7,
        color=muted,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "e3_risk_coverage.pdf", out_dir / "e3_risk_coverage.png"]
    for p in paths:
        fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- failure cases

CASE_KINDS = [
    ("Wrong answers V2 kept", "v2", "hallucinated", False),
    ("Correct answers V2 withheld", "v2", "correct", True),
    ("Correct answers V1 withheld (V2 kept them)", "v1", "correct", True),
]


def failure_cases(
    verified: pd.DataFrame, questions_path: Path, out_path: Path, n_per_kind: int = 2
) -> Path:
    """Up to `n_per_kind` cases of each kind in CASE_KINDS, one per field, seed 0 first."""
    questions = {q["question_id"]: q for q in _jsonl(questions_path)}
    case_key = [k for k in KEY if k != "run_id"] + ["run_id"]
    reasons = verified.pivot_table(index=case_key, columns="verifier", values="reason",
                                   aggfunc="first")  # fmt: skip
    withheld = verified.pivot_table(index=case_key, columns="verifier", values="withheld",
                                    aggfunc="first")  # fmt: skip
    # apply_verdicts replaces a withheld answer with UNKNOWN; V0 keeps the model's own answer.
    asserted = verified[verified["verifier"] == "v0"].set_index(case_key)["answer"]
    lines = ["# E3 failure cases", "",
             "From the test answers with a memo in context (seed 0 first; one per field per "
             "kind). A checker verifies support in the cited memo, not truth.", ""]  # fmt: skip
    for title, verifier, before, was_withheld in CASE_KINDS:
        sub = verified[(verified["verifier"] == verifier)
                       & (verified["correctness_before"] == before)
                       & (verified["withheld"] == was_withheld)]  # fmt: skip
        if verifier == "v1" and "v2" in withheld.columns:
            v2_kept = ~withheld["v2"].reindex(sub.set_index(case_key).index).fillna(True)
            sub = sub[v2_kept.to_numpy()]
        sub = sub.sort_values(["seed", "question_id", "model", "think", "condition"])
        picked = sub.drop_duplicates("field").head(n_per_kind)
        lines += [f"## {title}", ""]
        if picked.empty:
            lines += ["None in this run.", ""]
        for _, r in picked.iterrows():
            q = questions[r["question_id"]]
            why = reasons.loc[tuple(r[k] for k in case_key)]
            lines += [
                f"### {r['question_id']} ({q['qtype']}, {r['field']}): {r['model']}, thinking "
                f"{'on' if r['think'] else 'off'}, {r['condition']}",
                "",
                f"- **Question:** {q['text']}",
                f"- **Gold:** `{r['gold_value']}`",
                f"- **Model answer:** `{asserted.get(tuple(r[k] for k in case_key), r['answer'])}`"
                f"; cited `{r['cited_source_id']}`",
                f"- **Cited quote:** {json.dumps(r['quote']) if r['quote'] else '(none)'}",
                f"- **V1:** {why.get('v1', 'n/a')}",
                f"- **V2:** {why.get('v2', 'n/a')}",
                "",
            ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_path
