"""The agent graph: retrieve -> agent <-> tools -> verify -> finalize.

    retrieve   BM25 top-k memos for the question (the same retriever as E1's end-to-end run)
    agent      the frozen LLM, with tools; loops through `tools` until it gives a final answer
    tools      search_memos / read_memo / the exact calculator
    verify     V1 quote check on the final answer; a failing answer is withheld (-> UNKNOWN)
    finalize   emit the repo's JSON output format, so `ov score` style scoring applies

Rules carried over from the experiments: the model is frozen, no labels or answer key are
reachable from here, and a derived value is only trusted if a calculator tool produced it.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from optionverify.agent.llm import AssistantMessage, ChatLLM
from optionverify.agent.tools import CALCULATOR_TOOLS, TOOL_SCHEMAS, ToolBox
from optionverify.agent.trace import Tracer, null_tracer
from optionverify.parsing.parse_output import parse_output
from optionverify.schemas import UNKNOWN, ContextItem, Value
from optionverify.verify.quote_check import VerifierDecision, quote_check

MAX_STEPS = 6
TOP_K = 5
ABSTAIN = {"answer": UNKNOWN, "source_id": None, "quote": None}

Status = Literal["kept", "withheld", "abstained", "unparsed", "max_steps"]


class Verifier(Protocol):
    def __call__(
        self,
        answer: Value,
        source_id: str | None,
        quote: str | None,
        context: list[ContextItem],
        *,
        computed_values: Collection[Value],
        question: str | None = None,
    ) -> VerifierDecision: ...


class AgentState(TypedDict, total=False):
    question: str
    messages: list[dict[str, Any]]
    docs: list[ContextItem]  # everything the agent has been shown, in order
    steps: int
    pending: AssistantMessage | None
    final_text: str | None
    tool_log: list[dict[str, Any]]
    computed: list[Value]  # values returned by calculator tools
    content: str  # the final JSON string (what a scorer would read)
    status: Status
    reason: str


def _docs_message(docs: list[ContextItem], question: str) -> str:
    body = "".join(f"[DOCUMENT id={d.source_id}]\n{d.text}\n[END DOCUMENT]\n" for d in docs)
    return f"{body}\nQuestion: {question}"


def build_graph(
    llm: ChatLLM,
    toolbox: ToolBox,
    system_prompt: str,
    *,
    verifier: Verifier = quote_check,
    tracer: Tracer = null_tracer,
    max_steps: int = MAX_STEPS,
    top_k: int = TOP_K,
):
    def retrieve(state: AgentState) -> AgentState:
        ids = toolbox.index.retrieve(state["question"], top_k)
        docs = [d for i in ids if (d := toolbox.as_context(i))]
        tracer({"node": "retrieve", "question": state["question"], "retrieved": ids})
        return {
            "docs": docs,
            "steps": 0,
            "tool_log": [],
            "computed": [],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _docs_message(docs, state["question"])},
            ],
        }

    def agent(state: AgentState) -> AgentState:
        reply = llm.chat(state["messages"], TOOL_SCHEMAS)
        tracer(
            {
                "node": "agent",
                "step": state["steps"],
                "content": reply.content,
                "tool_calls": [
                    {"name": c.name, "arguments": c.arguments} for c in reply.tool_calls
                ],
            }
        )
        return {
            "messages": [*state["messages"], reply.to_message()],
            "pending": reply if reply.tool_calls else None,
            "final_text": None if reply.tool_calls else reply.content,
        }

    def route_after_agent(state: AgentState) -> str:
        if state.get("pending") is None:
            return "verify"
        return "tools" if state["steps"] < max_steps else "give_up"

    def tools(state: AgentState) -> AgentState:
        messages = list(state["messages"])
        docs = list(state["docs"])
        log = list(state["tool_log"])
        computed = list(state["computed"])
        for call in state["pending"].tool_calls:
            result = toolbox.dispatch(call.name, call.arguments)
            if call.name == "read_memo" and "text" in result:
                item = toolbox.as_context(call.arguments["source_id"])
                if item and all(d.source_id != item.source_id for d in docs):
                    docs.append(item)
            if call.name in CALCULATOR_TOOLS and "error" not in result:
                computed.append(result["result"])
            log.append({"name": call.name, "arguments": call.arguments, "result": result})
            tracer(
                {"node": "tools", "name": call.name, "arguments": call.arguments, "result": result}
            )
            payload = (
                result if call.name != "read_memo" else {**result, "text": result.get("text", "")}
            )
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(payload)}
            )
        return {
            "messages": messages,
            "docs": docs,
            "tool_log": log,
            "computed": computed,
            "steps": state["steps"] + 1,
            "pending": None,
        }

    def verify(state: AgentState) -> AgentState:
        text = state.get("final_text")
        parsed = parse_output(text, "stop", None)
        if parsed.status != "ok":
            # Keep the raw text so the scorer labels it invalid_json; never hide a failure.
            tracer({"node": "verify", "status": "unparsed", "reason": parsed.note})
            return {"content": text or "", "status": "unparsed", "reason": parsed.note}
        decision = verifier(
            parsed.answer,
            parsed.source_id,
            parsed.quote,
            state["docs"],
            computed_values=state["computed"],
            question=state["question"],
        )
        if parsed.answer == UNKNOWN:
            status: Status = "abstained"
            out = dict(ABSTAIN)
        elif decision.keep:
            status = "kept"
            out = {"answer": parsed.answer, "source_id": parsed.source_id, "quote": parsed.quote}
        else:
            status = "withheld"  # becomes UNKNOWN; a verifier never substitutes a value
            out = dict(ABSTAIN)
        tracer(
            {"node": "verify", "status": status, "reason": decision.reason, "answer": parsed.answer}
        )
        return {"content": json.dumps(out), "status": status, "reason": decision.reason}

    def give_up(state: AgentState) -> AgentState:
        tracer({"node": "give_up", "steps": state["steps"]})
        return {
            "content": json.dumps(ABSTAIN),
            "status": "max_steps",
            "reason": f"no final answer after {max_steps} tool rounds",
        }

    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieve)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("verify", verify)
    g.add_node("give_up", give_up)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "agent")
    g.add_conditional_edges("agent", route_after_agent, ["tools", "verify", "give_up"])
    g.add_edge("tools", "agent")
    g.add_edge("verify", END)
    g.add_edge("give_up", END)
    return g.compile()


def load_system_prompt(root: Path = Path(".")) -> str:
    return (root / "prompts" / "agent_system.txt").read_text(encoding="utf-8").strip()
