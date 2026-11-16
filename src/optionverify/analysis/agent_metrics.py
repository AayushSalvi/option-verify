"""Tool-use metrics for the agent extension, from a scored agent run.

Reads only the scored frame (which `scoring/` wrote, including the answer for each question).
Reference for a "right tool": a derived question needs the calculator that matches its derived
field, and nothing else needs a calculator.

- right_tool_rate         derived questions where the matching calculator was called
- calc_result_match_rate  of those, calls whose result equals the answer (right arguments)
- valid_call_rate         tool calls that ran without an argument error
- spurious_calc_rate      non-derived questions where a calculator was called anyway
Task success is the ordinary accuracy / selective-risk metrics on the same frame.
"""

from __future__ import annotations

import json

import pandas as pd

from optionverify.agent.tools import CALCULATOR_TOOLS
from optionverify.analysis.metrics import RatioMetric

TOLERANCE = 0.001


def _calls(cell: str | None) -> list[dict]:
    return json.loads(cell) if isinstance(cell, str) and cell else []


def _matches(result: object, gold: object) -> bool:
    return (
        isinstance(result, int | float)
        and not isinstance(result, bool)
        and isinstance(gold, int | float)
        and not isinstance(gold, bool)
        and abs(result - gold) <= TOLERANCE
    )


def add_tool_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    calls = out["tool_calls_json"].map(_calls)
    gold = out["gold_value"].map(lambda v: json.loads(v) if isinstance(v, str) else None)
    is_derived = out["qtype"] == "derived"
    out["is_derived"] = is_derived
    out["n_calls"] = calls.map(len).astype(float)
    out["n_valid_calls"] = calls.map(
        lambda cs: float(sum("error" not in c.get("result", {}) for c in cs))
    )
    out["called_calc"] = calls.map(lambda cs: any(c["name"] in CALCULATOR_TOOLS for c in cs))
    out["called_expected"] = [
        bool(d) and any(c["name"] == f for c in cs)
        for d, f, cs in zip(is_derived, out["field"], calls, strict=True)
    ]
    out["calc_matches_gold"] = [
        bool(d)
        and any(c["name"] == f and _matches(c.get("result", {}).get("result"), g) for c in cs)
        for d, f, cs, g in zip(is_derived, out["field"], calls, gold, strict=True)
    ]
    return out


AGENT_METRICS: dict[str, RatioMetric] = {
    m.name: m
    for m in [
        RatioMetric("right_tool_rate", lambda d: d["called_expected"], lambda d: d["is_derived"]),
        RatioMetric(
            "calc_result_match_rate",
            lambda d: d["calc_matches_gold"],
            lambda d: d["called_expected"],
        ),
        RatioMetric("valid_call_rate", lambda d: d["n_valid_calls"], lambda d: d["n_calls"]),
        RatioMetric("spurious_calc_rate", lambda d: d["called_calc"], lambda d: ~d["is_derived"]),
    ]
}


def status_counts(df: pd.DataFrame) -> pd.Series:
    """Final-status mix (kept / withheld / abstained / unparsed / max_steps)."""
    return df["agent_status"].value_counts().sort_index()
