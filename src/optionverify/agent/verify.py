"""Apply V0/V1/V2 to a finished agent run (`ov agent-verify --run runs/agent/<id>`).

Like `ov verify` for E3, on the agent's own answers: the run must have been made with the
`v0` checker, so each row's `content` is what the model answered. Each checker sees the
question, the answer, the cited source and quote, the memos the agent was shown, and (for V1)
the values its calculator calls returned. Never a label. Writes verdicts.parquet in the E3
format, so `scoring/verified.py` applies it unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from optionverify.agent.tools import CALCULATOR_TOOLS
from optionverify.contexts.build import load_corpus
from optionverify.parsing.parse_output import parse_output
from optionverify.schemas import UNKNOWN, ContextItem, Question, Value
from optionverify.verify.quote_check import VerifierDecision, quote_check
from optionverify.verify.run import KEY
from optionverify.verify.typed_verifier import typed_check

CHECKERS = ("v0", "v1", "v2")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def computed_values(row: dict[str, Any]) -> list[Value]:
    return [
        t["result"]["result"]
        for t in row.get("tool_calls") or []
        if t["name"] in CALCULATOR_TOOLS and "error" not in t["result"]
    ]


def decide(
    name: str, q: Question, row: dict[str, Any], docs: list[ContextItem]
) -> VerifierDecision:
    parsed = parse_output(row.get("content"), row.get("finish_reason"), q.field)
    if row.get("error") or parsed.status != "ok" or parsed.answer == UNKNOWN:
        return VerifierDecision(True, "nothing asserted", None)
    if name == "v0":
        return VerifierDecision(True, "no verification", None)
    if name == "v1":
        return quote_check(
            parsed.answer, parsed.source_id, parsed.quote, docs, field=q.field,
            computed_values=computed_values(row), question=q.text,
        )  # fmt: skip
    return typed_check(parsed.answer, parsed.source_id, docs, question=q.text, field_=q.field)


def verify_agent_run(run_dir: Path, data_dir: Path = Path("data")) -> Path:
    rows = _jsonl(run_dir / "raw.jsonl")
    made_with = {r.get("agent_verifier", "v1") for r in rows}
    if made_with != {"v0"}:
        raise ValueError(
            f"{run_dir} was run with checker(s) {sorted(made_with)}; apply checkers afterwards "
            "only to a `--verifier v0` run, whose answers were not filtered"
        )
    questions = {
        r["question_id"]: Question.model_validate(r)
        for r in _jsonl(data_dir / "questions" / "questions.jsonl")
    }
    texts = load_corpus(data_dir).texts
    out_rows = []
    for row in rows:
        q = questions[row["question_id"]]
        docs = [
            ContextItem(source_id=i, text=texts[i]) for i in row.get("context_source_ids") or []
        ]
        for name in CHECKERS:
            d = decide(name, q, row, docs)
            out_rows.append({**{k: row[k] for k in KEY}, "verifier": name, "keep": d.keep,
                             "reason": d.reason, "score": d.score})  # fmt: skip
    out = run_dir / "verdicts.parquet"
    pd.DataFrame(out_rows).to_parquet(out, index=False)
    return out
