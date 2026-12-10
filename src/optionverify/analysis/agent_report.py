"""Agent vs. single-pass report: tool-use metrics, final-status mix, and the risk-coverage
comparison against a baseline run (E1 outputs), all with event-clustered CIs.

    uv run ov agent-report --agent runs/agent/<id> --baseline runs/e1/<id> \\
        --baseline-condition correct+4

With verdicts.parquet from `ov agent-verify` (a `--verifier v0` run), the agent is reported
three times on the same answers: agent+v0 (no checker), agent+v1, agent+v2. Each is compared to
the single-pass baseline (restricted to the agent's questions and seeds) with the E4 matched-
coverage rule: a risk difference counts only if the coverage-difference CI lies within
+/- MATCH_MARGIN. Failure cases: results/failures/agent.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from optionverify.analysis import agent_metrics
from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci
from optionverify.analysis.e4_report import MATCH_MARGIN, verdict
from optionverify.analysis.risk_coverage import operating_points, paired_comparison
from optionverify.scoring.verified import apply_verdicts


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


def _matched(paired: pd.DataFrame) -> pd.DataFrame:
    cov = paired[paired["metric"] == "coverage"].iloc[0]
    risk = paired[paired["metric"] == "selective_risk"].iloc[0]
    matched = bool(-MATCH_MARGIN <= cov["lo"] and cov["hi"] <= MATCH_MARGIN)
    return paired.assign(matched_coverage=matched,
                         verdict=verdict(risk["lo"], risk["hi"], matched))  # fmt: skip


def build_report(
    agent: pd.DataFrame,
    baseline: pd.DataFrame | None,
    *,
    verdicts: pd.DataFrame | None = None,
    B: int = B_DEFAULT,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    if verdicts is not None:
        return _build_with_checkers(agent, baseline, verdicts, B=B, seed=seed)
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


def _build_with_checkers(
    agent: pd.DataFrame, baseline: pd.DataFrame | None, verdicts: pd.DataFrame, *, B: int,
    seed: int,
) -> dict[str, pd.DataFrame]:  # fmt: skip
    tables = build_report(agent, None, B=B, seed=seed)  # tool use and status: the raw answers
    verified = apply_verdicts(agent, verdicts)
    systems = {f"agent+{v}": g for v, g in verified.groupby("verifier", sort=True)}
    paired = []
    if baseline is not None and len(baseline):
        baseline = baseline[baseline["question_id"].isin(agent["question_id"])
                            & baseline["seed"].isin(agent["seed"])]  # fmt: skip
        for name, g in systems.items():
            paired.append(_matched(paired_comparison(g, baseline, B=B, seed=seed))
                          .assign(system=name, vs="single_pass"))  # fmt: skip
        systems["single_pass"] = baseline
    tables["operating_points"] = operating_points(systems, B=B, seed=seed)
    tables.pop("paired_agent_minus_single_pass", None)
    if paired:
        tables["paired_vs_single_pass"] = pd.concat(paired, ignore_index=True)
    tables["checker_effect"] = pd.DataFrame([
        {"system": name, "withheld": int(g["withheld"].sum()),
         "errors_removed": int((g["withheld"] & (g["correctness_before"] == "hallucinated")).sum()),
         "correct_withheld": int((g["withheld"] & (g["correctness_before"] == "correct")).sum())}
        for name, g in systems.items() if "withheld" in g
    ])  # fmt: skip
    return tables


def failure_cases(
    agent: pd.DataFrame, verdicts: pd.DataFrame | None, raw_path: Path, questions_path: Path,
    out_path: Path, n: int = 5,
) -> Path:  # fmt: skip
    """Wrong answers the agent still asserts (after V2 when verdicts exist), one per field,
    with the tool calls it made."""
    df = agent
    label = "no checker"
    if verdicts is not None:
        v = apply_verdicts(agent, verdicts)
        df, label = v[v["verifier"] == "v2"], "after V2"
    raw = {(r["question_id"], r["seed"]): r for r in map(
        json.loads, raw_path.read_text(encoding="utf-8").splitlines())}  # fmt: skip
    questions = {q["question_id"]: q for q in map(
        json.loads, questions_path.read_text(encoding="utf-8").splitlines())}  # fmt: skip
    bad = df[df["correctness"] == "hallucinated"].sort_values(["seed", "question_id"])
    picked = bad.drop_duplicates("field").head(n)
    lines = ["# Agent failure cases", "",
             f"Wrong answers the agent still asserts ({label}); one per field, seed 0 first.",
             ""]  # fmt: skip
    if picked.empty:
        lines += ["None in this run.", ""]
    for _, r in picked.iterrows():
        q, rr = questions[r["question_id"]], raw.get((r["question_id"], r["seed"]), {})
        calls = "; ".join(f"{t['name']}({json.dumps(t['arguments'])}) -> "
                          f"{json.dumps(t['result'])[:120]}"
                          for t in rr.get("tool_calls") or []) or "(none)"  # fmt: skip
        lines += [
            f"## {r['question_id']} ({q['qtype']}, {r['field']}): seed {r['seed']}, "
            f"{rr.get('steps', '?')} steps",
            "",
            f"- **Question:** {q['text']}",
            f"- **Gold:** `{r['gold_value']}`",
            f"- **Agent answer:** `{r['answer']}`; cited `{r['cited_source_id']}`",
            f"- **Cited quote:** {json.dumps(r['quote']) if r['quote'] else '(none)'}",
            f"- **Memos shown:** {', '.join(rr.get('context_source_ids') or []) or '(none)'}",
            f"- **Tool calls:** {calls}",
            "",
        ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_path


def write_report(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        p = out_dir / f"agent_{name}.csv"
        table.to_csv(p, index=False)
        paths.append(p)
    return paths
