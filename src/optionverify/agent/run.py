"""Run the agent on one question or a question file.

    uv run python -m optionverify.agent "How many shares per contract after the ROL split?"

Outputs one row per question in the same shape as an E1 raw.jsonl row (`content` is the final
JSON), plus the agent's own fields: status, tool calls, steps, and the memos it was shown.

The verify node's checker is one of VERIFIERS. With `v0` (keep everything) the final answer is
the model's own, so V1 and V2 can be applied afterwards to the same answers (`ov agent-verify`),
as E3 does for single-pass answers; the checker runs after generation and never changes it.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Any

from optionverify.agent.graph import Verifier, build_graph, load_system_prompt
from optionverify.agent.llm import ChatLLM
from optionverify.agent.tools import ToolBox
from optionverify.agent.trace import Tracer, null_tracer
from optionverify.contexts.build import load_corpus
from optionverify.schemas import ContextItem, Value
from optionverify.verify.quote_check import VerifierDecision, quote_check
from optionverify.verify.typed_verifier import typed_check


def keep_all(
    answer: Value, source_id: str | None, quote: str | None, context: list[ContextItem], *,
    computed_values: Collection[Value], question: str | None = None,
) -> VerifierDecision:  # fmt: skip
    return VerifierDecision(True, "no verification", None)


def typed(
    answer: Value, source_id: str | None, quote: str | None, context: list[ContextItem], *,
    computed_values: Collection[Value], question: str | None = None,
) -> VerifierDecision:  # fmt: skip
    """V2 through its own interface; it recomputes derived values with calc/ itself."""
    return typed_check(answer, source_id, context, question=question or "")


VERIFIERS: dict[str, Verifier] = {"v0": keep_all, "v1": quote_check, "v2": typed}


def make_toolbox(data_dir: Path = Path("data")) -> ToolBox:
    return ToolBox(load_corpus(data_dir).texts)


def run_agent(
    question: str,
    llm: ChatLLM,
    toolbox: ToolBox,
    *,
    system_prompt: str | None = None,
    verifier: Verifier = quote_check,
    tracer: Tracer = null_tracer,
    callbacks: list[Any] | None = None,
    root: Path = Path("."),
) -> dict[str, Any]:
    graph = build_graph(
        llm, toolbox, system_prompt or load_system_prompt(root), verifier=verifier, tracer=tracer
    )
    config = {"callbacks": callbacks} if callbacks else {}
    state = graph.invoke({"question": question}, config=config)
    return {
        "content": state["content"],
        "status": state["status"],
        "reason": state["reason"],
        "steps": state["steps"],
        "tool_calls": [
            {"name": t["name"], "arguments": t["arguments"], "result": t["result"]}
            for t in state["tool_log"]
        ],
        "context_source_ids": [d.source_id for d in state["docs"]],
        "draft": state.get("final_text"),  # the model's final message, before the checker
    }
