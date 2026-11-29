"""E1 end-to-end add-on: BM25 retrieval instead of a hand-picked context.

    uv run ov bm25-report --run runs/e1/<bm25 run> [--oracle runs/e1/<E1 run>]   (after `ov score`)

Each row's retrieved memos come from raw.jsonl (`context_source_ids`); `retrieved` is whether
the event's own memo is among them (data/events.csv, not the answer key). An error is any
label other than correct or correct_abstain (so over-abstention and invalid output count). An
error with the memo missing is a retrieval miss; with the memo retrieved, a generation error.

Tables (results/tables/e1_bm25_*.csv), 95% event-clustered bootstrap CIs:
  summary    recall@5 and every EVALUATION.md metric per (model, think)
  errors     error rate, and the share of errors that are retrieval misses vs. generation
             errors, per (model, think); hallucinations split the same way
  vs_oracle  (with --oracle) bm25 minus the E1 `correct` condition on the same model and
             thinking mode, paired over the same events: the cost of retrieving the memo
             instead of being handed it
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from optionverify.analysis.bootstrap import B_DEFAULT, bootstrap_ci, bootstrap_diff
from optionverify.analysis.metrics import METRICS, RatioMetric
from optionverify.contexts.build import load_corpus
from optionverify.schemas import CorrectnessLabel as C

KEY = ["question_id", "model", "think", "seed", "condition"]
GROUP = ["model", "think"]
OK_LABELS = [C.CORRECT.value, C.CORRECT_ABSTAIN.value]


def _all(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)


def _error(df: pd.DataFrame) -> pd.Series:
    return ~df["correctness"].isin(OK_LABELS)


def _halluc(df: pd.DataFrame) -> pd.Series:
    return df["correctness"] == C.HALLUCINATED.value


BM25_METRICS: dict[str, RatioMetric] = {
    m.name: m
    for m in [
        RatioMetric("recall_at_5", lambda d: d["retrieved"], _all),
        RatioMetric("error_rate", _error, _all),
        RatioMetric("retrieval_miss_share", lambda d: _error(d) & ~d["retrieved"], _error),
        RatioMetric("generation_error_share", lambda d: _error(d) & d["retrieved"], _error),
        RatioMetric("hallucination_miss_share", lambda d: _halluc(d) & ~d["retrieved"], _halluc),
        RatioMetric("error_rate_when_retrieved", _error, lambda d: d["retrieved"]),
        RatioMetric("error_rate_when_missed", _error, lambda d: ~d["retrieved"]),
    ]
}


def load_bm25(run_dir: Path, data_dir: Path = Path("data")) -> pd.DataFrame:
    """scored.parquet joined to the retrieved ids in raw.jsonl, plus the `retrieved` flag."""
    scored = pd.read_parquet(run_dir / "scored.parquet")
    scored = scored[scored["condition"] == "bm25"]
    if scored.empty:
        raise ValueError(f"{run_dir} has no bm25 rows; run configs/e1_bm25.yaml first")
    ids = {}
    for line in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["condition"] == "bm25":
            ids[tuple(r[k] for k in KEY)] = r["context_source_ids"]
    correct_memo = load_corpus(data_dir).correct_memo
    scored = scored.assign(
        context_source_ids=[ids[tuple(r[k] for k in KEY)] for _, r in scored.iterrows()]
    )
    scored["retrieved"] = [
        correct_memo[e] in got
        for e, got in zip(scored["event_id"], scored["context_source_ids"], strict=True)
    ]
    return scored.reset_index(drop=True)


def _row(key: dict, name: str, est) -> dict:
    return {**key, "metric": name, "point": est.point, "lo": est.lo, "hi": est.hi,
            "n_events": est.n_events, "n_rows": est.n_rows}  # fmt: skip


def build_tables(
    df: pd.DataFrame,
    oracle: pd.DataFrame | None = None,
    *,
    B: int = B_DEFAULT,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    summary, errors = [], []
    for key, g in df.groupby(GROUP, sort=True):
        k = dict(zip(GROUP, key, strict=True))
        summary.append(_row(k, "recall_at_5", bootstrap_ci(g, BM25_METRICS["recall_at_5"],
                                                            B=B, seed=seed)))  # fmt: skip
        for name, metric in METRICS.items():
            summary.append(_row(k, name, bootstrap_ci(g, metric, B=B, seed=seed)))
        counts = {"n_errors": int(_error(g).sum()),
                  "n_retrieval_miss": int((_error(g) & ~g["retrieved"]).sum())}  # fmt: skip
        for name, metric in BM25_METRICS.items():
            if name != "recall_at_5":
                errors.append({**_row(k, name, bootstrap_ci(g, metric, B=B, seed=seed)),
                               **counts})  # fmt: skip
    tables = {"summary": pd.DataFrame(summary), "errors": pd.DataFrame(errors)}

    if oracle is not None:
        rows = []
        for key, g in df.groupby(GROUP, sort=True):
            k = dict(zip(GROUP, key, strict=True))
            o = oracle[(oracle["condition"] == "correct") & (oracle["model"] == k["model"])
                       & (oracle["think"] == k["think"])]  # fmt: skip
            o = o[o["question_id"].isin(g["question_id"]) & o["seed"].isin(g["seed"])]
            if o.empty:
                continue
            for name in ("hallucination_rate", "coverage", "accuracy_answerable",
                         "selective_risk"):  # fmt: skip
                est = bootstrap_diff(g, o, name, B=B, seed=seed)
                rows.append({**k, "diff_of": "bm25 - correct", "metric": name, "diff": est.point,
                             "lo": est.lo, "hi": est.hi, "n_events": est.n_events})  # fmt: skip
        tables["vs_oracle"] = pd.DataFrame(rows)
    return tables


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        p = out_dir / f"e1_bm25_{name}.csv"
        table.to_csv(p, index=False)
        paths.append(p)
    return paths
