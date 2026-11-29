"""V3 (MiniCheck) next to V0/V1/V2: calibrate the threshold on dev, apply it to test.

    uv run ov v3-score --run runs/e1/<dev run>  &&  uv run ov v3-calibrate --run runs/e1/<dev run>
    uv run ov v3-score --run runs/e1/<test run> &&  uv run ov v3-report --run runs/e1/<test run>

Calibration rule (fixed before any MiniCheck score existed): on the dev answers, pick the
threshold in THRESHOLDS that maximizes errors removed minus false rejections (Youden's J over
hallucinated vs. correct answers); ties go to the threshold nearest 0.5. It is written to
results/v3_threshold.json with the whole dev grid, and `v3-report` refuses a threshold file
calibrated on a test run.

Test tables (results/tables/e3_v3_*.csv): the E3 tables (analysis/e3_report.py) with V3 added
to the V0/V1/V2 verdicts from `ov verify`; `curve` sweeps the V3 threshold per model next to
the V0/V1/V2 operating points. Figure: results/figures/e3_v3_risk_coverage.pdf/.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from optionverify.analysis import e3_report
from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci
from optionverify.schemas import CorrectnessLabel as C
from optionverify.scoring.verified import apply_verdicts
from optionverify.verify.run import KEY

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 ... 0.95
SYSTEM_COLOR = {**e3_report.SYSTEM_COLOR, "v3": "#eda100"}  # validated with v1, v2 (all pairs)
SYSTEM_LABEL = {**e3_report.SYSTEM_LABEL, "v3": "V3 MiniCheck"}


def load_scores(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "v3_scores.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `ov v3-score --run {run_dir}` first")
    return pd.read_parquet(path)


def verdicts(scores: pd.DataFrame, threshold: float, name: str = "v3") -> pd.DataFrame:
    """keep = nothing asserted (no score) or score >= threshold."""
    keep = scores["score"].isna() | (scores["score"] >= threshold)
    return scores[KEY].assign(verifier=name, keep=keep.to_numpy())


# --------------------------------------------------------------------------- calibration


def calibrate(dev_run: Path, thresholds: list[float] = THRESHOLDS) -> dict:
    scored = pd.read_parquet(dev_run / "scored.parquet")
    split = json.loads((dev_run / "meta.json").read_text(encoding="utf-8")).get("split")
    if split != "dev":
        raise ValueError(f"{dev_run} is a {split!r} run; calibrate on dev only")
    df = scored.merge(load_scores(dev_run), on=KEY, how="inner", validate="one_to_one")
    bad = df["correctness"] == C.HALLUCINATED.value
    good = df["correctness"] == C.CORRECT.value
    grid = []
    for t in thresholds:
        withheld = df["score"].notna() & (df["score"] < t)
        removed = float((bad & withheld).sum() / bad.sum()) if bad.any() else float("nan")
        false_rej = float((good & withheld).sum() / good.sum()) if good.any() else float("nan")
        grid.append({"threshold": t, "errors_removed": removed, "false_rejection": false_rej,
                     "j": removed - false_rej})  # fmt: skip
    valid = [g for g in grid if g["j"] == g["j"]]  # drop NaN
    if not valid:
        raise ValueError("dev run has no hallucinated or no correct answers; cannot calibrate")
    best = max(valid, key=lambda g: (round(g["j"], 12), -abs(g["threshold"] - 0.5)))
    return {
        "threshold": best["threshold"],
        "rule": "max over dev of errors_removed - false_rejection; ties -> nearest 0.5",
        "dev_run": dev_run.name,
        "n_hallucinated": int(bad.sum()),
        "n_correct": int(good.sum()),
        "grid": grid,
    }


def write_threshold(result: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path


def read_threshold(path: Path) -> float:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not result.get("dev_run", "").startswith("e1-dev-"):
        raise ValueError(f"{path} was not calibrated on a dev run ({result.get('dev_run')})")
    return float(result["threshold"])


# --------------------------------------------------------------------------- test report


def build(
    run_dir: Path, threshold: float, *, B: int = B_DEFAULT, curve_B: int = 2000, seed: int = 0
) -> dict[str, pd.DataFrame]:
    scored = pd.read_parquet(run_dir / "scored.parquet")
    base = pd.read_parquet(run_dir / "verdicts.parquet")
    scores = load_scores(run_dir)
    verified = apply_verdicts(scored, pd.concat([base, verdicts(scores, threshold)]))
    tables = e3_report.build_tables(verified, B=B, seed=seed)

    sweep = apply_verdicts(
        scored, pd.concat([verdicts(scores, t, f"v3@{t:g}") for t in THRESHOLDS])
    )
    points = verified[verified["verifier"].isin(["v0", "v1", "v2"])]
    rows = []
    for (model, ver), g in pd.concat([points, sweep]).groupby(["model", "verifier"]):
        cov = bootstrap_ci(g, "coverage", B=curve_B, seed=seed)
        risk = bootstrap_ci(g, "selective_risk", B=curve_B, seed=seed)
        system, _, t = ver.partition("@")
        rows.append({"model": model, "system": system, "threshold": float(t) if t else None,
                     "operating": (not t) or float(t) == threshold, "coverage": cov.point,
                     "coverage_lo": cov.lo, "coverage_hi": cov.hi,
                     "selective_risk": risk.point, "risk_lo": risk.lo,
                     "risk_hi": risk.hi})  # fmt: skip
    tables["curve"] = pd.DataFrame(rows).sort_values(
        ["model", "system", "threshold"], na_position="first"
    )
    return tables


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        p = out_dir / f"e3_v3_{name}.csv"
        table.to_csv(p, index=False)
        paths.append(p)
    return paths


def figure(curve: pd.DataFrame, out_dir: Path) -> list[Path]:
    """V3 threshold sweep as a line, the calibrated V3 point ringed; V0/V1/V2 as points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#5f5e58", "#e4e3de"
    models = sorted(curve["model"].unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(4.4 * len(models), 4.0), squeeze=False, sharex=True, sharey=True
    )
    for ax, model in zip(axes[0], models, strict=True):
        sub = curve[curve["model"] == model]
        v3 = sub[sub["system"] == "v3"].sort_values("threshold")
        ax.plot(v3["coverage"] * 100, v3["selective_risk"] * 100, color=SYSTEM_COLOR["v3"],
                linewidth=2, marker="o", markersize=4, zorder=3,
                label=f"{SYSTEM_LABEL['v3']} (threshold sweep)")  # fmt: skip
        op = v3[v3["operating"]]
        ax.plot(op["coverage"] * 100, op["selective_risk"] * 100, marker="o", markersize=11,
                markerfacecolor="none", markeredgecolor=ink, markeredgewidth=1.5,
                linestyle="none", zorder=4, label="V3 at dev-calibrated threshold")  # fmt: skip
        for system in ("v0", "v1", "v2"):
            r = sub[sub["system"] == system]
            if r.empty:
                continue
            x, y = float(r["coverage"].iloc[0]) * 100, float(r["selective_risk"].iloc[0]) * 100
            ax.plot(x, y, marker="s", markersize=8, color=SYSTEM_COLOR[system],
                    markeredgecolor="white", markeredgewidth=1.5, linestyle="none", zorder=5,
                    label=SYSTEM_LABEL[system])  # fmt: skip
            ax.annotate(system.upper(), (x, y), xytext=(6, 4), textcoords="offset points",
                        fontsize=7, color=muted)  # fmt: skip
        ax.set_title(model, fontsize=10, color=ink)
        ax.set_xlabel("Coverage (answered)", fontsize=9, color=ink)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.set_ylim(bottom=0)
        ax.grid(color=grid, linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(muted)
        ax.tick_params(axis="both", colors=muted, labelsize=8, length=0)
    axes[0][0].set_ylabel("Selective risk (wrong among answered)", fontsize=9, color=ink)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "e3_v3_risk_coverage.pdf", out_dir / "e3_v3_risk_coverage.png"]
    for p in paths:
        fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    return paths
