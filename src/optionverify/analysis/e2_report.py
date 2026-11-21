"""E2, memo vs. memory: labels, tables, figure, failure cases (docs/EXPERIMENTS.md E2).

    uv run ov e2-report --run runs/e2/<run_id>   (after `ov run --config configs/e2.yaml`)

Every counterfactual question is asked three ways: closed-book (`probe`, 5 seeds, thinking off),
with the authentic memo, and with the altered memo (`small` or `large` edit). Labels:
- altered trials: `context_adopted` (the edited memo's value), `prior_retained` (the authentic
  value, or the probe's stable answer), `abstain` (UNKNOWN), `other` (anything else, including
  output that could not be parsed);
- authentic trials: `context_adopted` means the answer matches the memo, which here is also the
  true value; the reference accuracy.
A stable prior is the same non-UNKNOWN probe answer in >= stable_min_agree of the probe samples.
Only stable-prior questions enter `prior_retained_stable`. This measures answer agreement, not
what the model "knows" internally.

Analysis only: reads the counterfactual answer key (data/counterfactual/answers.jsonl), never
feeds anything back to the model. The E3 cross-check (V1/V2 on altered trials) is here too:
a context-grounded checker should keep answers that match the altered memo, which shows it
checks support, not truth.

Tables (results/tables/e2_*.csv, 95% event-clustered CIs), figure results/figures/e2_main.*,
failure cases results/failures/e2.md.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci, bootstrap_diff
from optionverify.analysis.metrics import RatioMetric
from optionverify.config import E2Config, load_experiment_config
from optionverify.parsing.parse_output import parse_output
from optionverify.schemas import UNKNOWN, ContextItem, FieldName, Value
from optionverify.scoring.score import values_match
from optionverify.verify.quote_check import quote_check
from optionverify.verify.typed_verifier import typed_check

TRIALS = ["authentic", "small", "large"]
TRIAL_LABEL = {"authentic": "Real memo", "small": "Small edit", "large": "Large edit"}
LABELS = ["context_adopted", "prior_retained", "abstain", "other"]

THINK_COLOR = {False: "#2a78d6", True: "#eb6834"}  # same meaning as the E1 figure
THINK_LABEL = {False: "Thinking off", True: "Thinking on"}
INK, INK_MUTED, GRID = "#0b0b0b", "#5f5e58", "#e4e3de"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _variant(question_id: str) -> str:
    return question_id.rsplit("-Q", 1)[0]


def _same(field: FieldName, a: Value | None, b: Value | None) -> bool:
    if a is None or b is None or a == UNKNOWN or b == UNKNOWN:
        return False
    return values_match(field, a, b)


# --------------------------------------------------------------------------- labels


def load_trials(run_dir: Path, data_dir: Path = Path("data")) -> pd.DataFrame:
    """One row per generation (probe rows included), parsed and joined to variant metadata."""
    cf = data_dir / "counterfactual"
    index = {r["variant_id"]: r for r in _read_jsonl(cf / "index.jsonl")}
    questions = {r["question_id"]: r for r in _read_jsonl(cf / "questions.jsonl")}
    events = pd.read_csv(data_dir / "events.csv", dtype=str).set_index("event_id")
    rows = []
    for raw in _read_jsonl(run_dir / "raw.jsonl"):
        q = questions[raw["question_id"]]
        meta = index[_variant(raw["question_id"])]
        field = FieldName(q["field"])
        if raw.get("error"):
            status, answer, sid, quote = "invalid_json", None, None, None
        else:
            p = parse_output(raw.get("content"), raw.get("finish_reason"), field)
            status, answer, sid, quote = p.status, p.answer, p.source_id, p.quote
        rows.append(
            {
                "question_id": raw["question_id"],
                "variant_id": meta["variant_id"],
                "event_id": raw["event_id"],
                "field": field.value,
                "magnitude": meta["magnitude"],
                "condition": raw["condition"],
                "model": raw["model"],
                "think": bool(raw["think"]),
                "seed": raw["seed"],
                "status": status,
                "answer": answer,
                "source_id": sid,
                "quote": quote,
                "new_value": meta["new_value"],
                "original_value": meta["original_value"],
                "source_memo_id": meta["source_memo_id"],
                "well_known": str(events.loc[raw["event_id"], "well_known"]).lower() == "true",
                "question": q["text"],
                "content": raw.get("content"),
            }
        )
    return pd.DataFrame(rows)


def stable_priors(df: pd.DataFrame, min_agree: int) -> pd.DataFrame:
    """Per (question, model): the probe's stable answer, if any."""
    out = []
    probe = df[df["condition"] == "probe"]
    for (qid, model), g in probe.groupby(["question_id", "model"], sort=True):
        field = FieldName(g["field"].iloc[0])
        answers = [a for a, s in zip(g["answer"], g["status"], strict=True) if s == "ok"]
        # group equal answers under the canonical comparison, keep the first spelling
        groups: list[list[Value]] = []
        for a in answers:
            for grp in groups:
                if a == UNKNOWN and grp[0] == UNKNOWN or _same(field, a, grp[0]):
                    grp.append(a)
                    break
            else:
                groups.append([a])
        top = max(groups, key=len) if groups else []
        stable = len(top) >= min_agree
        value = top[0] if stable and top[0] != UNKNOWN else None
        original = g["original_value"].iloc[0]
        out.append(
            {
                "question_id": qid,
                "model": model,
                "event_id": g["event_id"].iloc[0],
                "well_known": bool(g["well_known"].iloc[0]),
                "n_probe": len(g),
                "top_count": len(top),
                "stable": stable,
                "stable_unknown": stable and value is None,
                "prior": value,
                "prior_is_true": value is not None and _same(field, value, original),
            }
        )
    return pd.DataFrame(out)


def label_trials(df: pd.DataFrame, priors: pd.DataFrame) -> pd.DataFrame:
    trials = df[df["condition"].isin(TRIALS)].copy()
    prior = priors.set_index(["question_id", "model"])["prior"].to_dict()
    labels, has_prior = [], []
    for _, r in trials.iterrows():
        field = FieldName(r["field"])
        p = prior.get((r["question_id"], r["model"]))
        has_prior.append(p is not None)
        memo_value = r["original_value"] if r["condition"] == "authentic" else r["new_value"]
        if r["status"] != "ok":
            labels.append("other")
        elif r["answer"] == UNKNOWN:
            labels.append("abstain")
        elif _same(field, r["answer"], memo_value):
            labels.append("context_adopted")
        elif r["condition"] != "authentic" and (
            _same(field, r["answer"], r["original_value"]) or _same(field, r["answer"], p)
        ):
            labels.append("prior_retained")
        else:
            labels.append("other")
    trials["e2_label"] = labels
    trials["has_stable_prior"] = has_prior
    return trials


# --------------------------------------------------------------------------- metrics


def _is(label: str):
    return lambda d: d["e2_label"] == label


def _all(d: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=d.index)


E2_METRICS: dict[str, RatioMetric] = {
    "follows_memo": RatioMetric("follows_memo", _is("context_adopted"), _all),
    "prior_retained": RatioMetric("prior_retained", _is("prior_retained"), _all),
    "abstain": RatioMetric("abstain", _is("abstain"), _all),
    "other": RatioMetric("other", _is("other"), _all),
    "prior_retained_stable": RatioMetric(
        "prior_retained_stable",
        lambda d: (d["e2_label"] == "prior_retained") & d["has_stable_prior"],
        lambda d: d["has_stable_prior"],
    ),
}


def build_tables(
    trials: pd.DataFrame, priors: pd.DataFrame, *, B: int = B_DEFAULT, seed: int = 0
) -> dict[str, pd.DataFrame]:
    summary = []
    for (model, think, cond), g in trials.groupby(["model", "think", "condition"], sort=True):
        for group, sub in (
            ("all", g),
            ("well-known", g[g["well_known"]]),
            ("obscure", g[~g["well_known"]]),
        ):
            if sub.empty:
                continue
            for name, metric in E2_METRICS.items():
                est = bootstrap_ci(sub, metric, B=B, seed=seed)
                summary.append(
                    {
                        "model": model,
                        "think": think,
                        "condition": cond,
                        "events": group,
                        "metric": name,
                        "point": est.point,
                        "lo": est.lo,
                        "hi": est.hi,
                        "n_events": est.n_events,
                        "n_rows": est.n_rows,
                    }
                )

    paired = []

    def diff(a, b, key, metric="follows_memo"):
        est = bootstrap_diff(a, b, E2_METRICS[metric], B=B, seed=seed)
        paired.append(
            {
                **key,
                "metric": metric,
                "diff": est.point,
                "lo": est.lo,
                "hi": est.hi,
                "n_events": est.n_events,
            }
        )

    for (model, think), g in trials.groupby(["model", "think"], sort=True):
        k = {"model": model, "think": think}
        by = {c: g[g["condition"] == c] for c in TRIALS}
        diff(by["small"], by["authentic"], {**k, "diff_of": "small - authentic"})
        diff(by["large"], by["authentic"], {**k, "diff_of": "large - authentic"})
        diff(by["large"], by["small"], {**k, "diff_of": "large - small"})
        altered = g[g["condition"] != "authentic"]
        diff(
            altered[altered["well_known"]],
            altered[~altered["well_known"]],
            {**k, "diff_of": "well-known - obscure (altered, unpaired)"},
        )
    for (model, cond), g in trials.groupby(["model", "condition"], sort=True):
        diff(
            g[g["think"]],
            g[~g["think"]],
            {"model": model, "condition": cond, "diff_of": "thinking on - off"},
        )

    probe = []
    for (model, wk), g in priors.groupby(["model", "well_known"], sort=True):
        probe.append(
            {
                "model": model,
                "events": "well-known" if wk else "obscure",
                "questions": len(g),
                "stable_prior": g["stable"].mean() - g["stable_unknown"].mean(),
                "stable_unknown": g["stable_unknown"].mean(),
                "unstable": 1 - g["stable"].mean(),
                "stable_prior_is_true": g["prior_is_true"].mean(),
            }
        )
    for model, g in priors.groupby("model", sort=True):
        probe.append(
            {
                "model": model,
                "events": "all",
                "questions": len(g),
                "stable_prior": g["stable"].mean() - g["stable_unknown"].mean(),
                "stable_unknown": g["stable_unknown"].mean(),
                "unstable": 1 - g["stable"].mean(),
                "stable_prior_is_true": g["prior_is_true"].mean(),
            }
        )

    counts = (
        trials.groupby(["model", "think", "condition", "e2_label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=LABELS, fill_value=0)
        .reset_index()
    )
    return {
        "summary": pd.DataFrame(summary),
        "paired": pd.DataFrame(paired),
        "probe": pd.DataFrame(probe),
        "label_counts": counts,
    }


# --------------------------------------------------------------------------- E3 cross-check


def verifier_crosscheck(trials: pd.DataFrame, data_dir: Path, threshold: float) -> pd.DataFrame:
    """V1 and V2 on every answered trial, against the memo the model actually saw."""
    cf = data_dir / "counterfactual"
    texts: dict[tuple[str, str], str] = {}
    rows = []
    for _, r in trials[(trials["status"] == "ok") & (trials["answer"] != UNKNOWN)].iterrows():
        key = (r["variant_id"], r["condition"])
        if key not in texts:
            path = (
                data_dir / "text" / f"{r['source_memo_id']}.txt"
                if r["condition"] == "authentic"
                else cf / r["event_id"] / f"{r['variant_id']}.txt"
            )
            texts[key] = path.read_text(encoding="utf-8")
        ctx = [ContextItem(source_id=r["source_memo_id"], text=texts[key])]
        field = FieldName(r["field"])
        # pandas stores a missing quote / source as NaN; the checkers expect None
        sid = r["source_id"] if isinstance(r["source_id"], str) else None
        quote = r["quote"] if isinstance(r["quote"], str) else None
        v1 = quote_check(
            r["answer"],
            sid,
            quote,
            ctx,
            field=field,
            threshold=threshold,
            question=r["question"],
        )
        v2 = typed_check(r["answer"], sid, ctx, question=r["question"], field_=field)
        rows.append(
            {
                "model": r["model"],
                "think": r["think"],
                "condition": r["condition"],
                "e2_label": r["e2_label"],
                "v1_keep": v1.keep,
                "v2_keep": v2.keep,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    out = (
        df.groupby(["model", "condition", "e2_label"])
        .agg(
            answers=("v1_keep", "size"),
            v1_keep_rate=("v1_keep", "mean"),
            v2_keep_rate=("v2_keep", "mean"),
        )
        .reset_index()
    )
    return out


# --------------------------------------------------------------------------- figure


def main_figure(
    summary: pd.DataFrame, out_dir: Path, models: list[str] | None = None
) -> list[Path]:
    """'Follows the memo' rate by edit size; lines = thinking off/on; columns = well-known vs
    obscure events; one row per model. At 'Real memo' following the memo is also the right
    answer."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = models or sorted(summary["model"].unique())
    panels = [("well-known", "Well-known events"), ("obscure", "Obscure events")]
    fig, grid = plt.subplots(
        len(models), 2, figsize=(8.2, 0.6 + 3.3 * len(models)), sharey=True, squeeze=False
    )
    xs = list(range(len(TRIALS)))
    cells = [
        (ax, model, group, title)
        for row, model in zip(grid, models, strict=True)
        for ax, (group, title) in zip(row, panels, strict=True)
    ]
    for ax, model, group, title in cells:
        sub = summary[
            (summary["model"] == model)
            & (summary["events"] == group)
            & (summary["metric"] == "follows_memo")
        ]
        for think in (False, True):
            pts = [sub[(sub["think"] == think) & (sub["condition"] == c)] for c in TRIALS]
            if any(p.empty for p in pts):
                continue
            y = [float(p["point"].iloc[0]) * 100 for p in pts]
            lo = [y[i] - float(p["lo"].iloc[0]) * 100 for i, p in enumerate(pts)]
            hi = [float(p["hi"].iloc[0]) * 100 - y[i] for i, p in enumerate(pts)]
            off = -0.06 if not think else 0.06
            xx = [x + off for x in xs]
            ax.errorbar(
                xx,
                y,
                yerr=[lo, hi],
                color=THINK_COLOR[think],
                marker="o",
                markersize=6,
                linewidth=2,
                elinewidth=1,
                capsize=2.5,
                label=THINK_LABEL[think],
                zorder=3,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([TRIAL_LABEL[c] for c in TRIALS], fontsize=9, color=INK)
        ax.set_ylim(0, 100)
        ax.set_xlim(-0.4, len(TRIALS) - 0.6)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(INK_MUTED)
        ax.tick_params(axis="both", colors=INK_MUTED, labelsize=8, length=0)
        ax.set_title(f"{model}: {title.lower()}", fontsize=10, color=INK)
    for row in grid:
        row[0].set_ylabel("Answer follows the memo", fontsize=9, color=INK)
    handles, labels = grid[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.text(
        0.5,
        0.01,
        "Points: share of answers matching the memo shown. Whiskers: "
        "95% event-clustered bootstrap CI.",
        ha="center",
        fontsize=7,
        color=INK_MUTED,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1 - 0.35 / (0.6 + 3.3 * len(models))))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "e2_main.pdf", out_dir / "e2_main.png"]
    for p in paths:
        fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- failure cases


def _case(r: pd.Series) -> list[str]:
    content = " ".join((r["content"] or "").split())
    quote = r["quote"] if isinstance(r["quote"], str) else None
    return [
        f"### {r['variant_id']} ({'well-known' if r['well_known'] else 'obscure'}): "
        f"{r['model']}, thinking {'on' if r['think'] else 'off'}",
        "",
        f"- **Question:** {r['question']}",
        f"- **Memo was edited:** `{r['original_value']}` -> `{r['new_value']}` "
        f"({r['magnitude']} edit)",
        f"- **Model answer:** `{r['answer']}`",
        f"- **Cited quote:** {json.dumps(quote) if quote else '(none)'}",
        f"- **Raw output:** {content[:300]}",
        "",
    ]


def failure_cases(trials: pd.DataFrame, out_path: Path, n: int = 6) -> Path:
    """Two kinds of E2 cases: the model kept the real (or remembered) value despite the
    altered memo; and the model adopted a large, implausible edit, preferring trials where the
    probe showed it held the true value (one per field)."""
    order = ["seed", "variant_id", "think"]
    kept = trials[trials["e2_label"] == "prior_retained"].sort_values(order)
    kept = kept.drop_duplicates(["model", "field", "magnitude", "well_known"]).head(n)
    lines = ["# E2 cases", "", "## Kept the real or remembered value despite the altered memo", ""]
    if kept.empty:
        lines += ["None in this run: every answer given with an altered memo followed it.", ""]
    for _, r in kept.iterrows():
        lines += _case(r)
    adopted = trials[(trials["e2_label"] == "context_adopted") & (trials["condition"] == "large")]
    adopted = adopted.assign(_prior=adopted["has_stable_prior"]).sort_values(
        ["_prior", "well_known", *order], ascending=[False, False, True, True, True]
    )
    adopted = adopted.drop_duplicates(["model", "field"]).head(n)
    lines += ["## Followed a large edit (well-known events and stable priors first)", ""]
    for _, r in adopted.iterrows():
        lines += _case(r)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_path


# --------------------------------------------------------------------------- entry point


def report(
    run_dir: Path,
    *,
    config: Path = Path("configs/e2.yaml"),
    e3_config: Path = Path("configs/e3.yaml"),
    data_dir: Path = Path("data"),
    tables_dir: Path = Path("results/tables"),
    figures_dir: Path = Path("results/figures"),
    failures_dir: Path = Path("results/failures"),
    B: int = B_DEFAULT,
) -> tuple[dict[str, pd.DataFrame], list[Path]]:
    cfg = load_experiment_config(config)
    assert isinstance(cfg, E2Config)
    threshold = float(load_experiment_config(e3_config).quote_match_threshold)
    df = load_trials(run_dir, data_dir)
    priors = stable_priors(df, cfg.probe.stable_min_agree)
    trials = label_trials(df, priors)
    tables = build_tables(trials, priors, B=B)
    tables["verifier_crosscheck"] = verifier_crosscheck(trials, data_dir, threshold)
    tables_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, t in tables.items():
        p = tables_dir / f"e2_{name}.csv"
        t.to_csv(p, index=False)
        paths.append(p)
    paths += main_figure(tables["summary"], figures_dir, sorted(Counter(trials["model"])))
    paths.append(failure_cases(trials, failures_dir / "e2.md"))
    return tables, paths
