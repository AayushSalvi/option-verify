"""The agent's tools: memo search, memo reading, and the exact calculator.

Tools never raise: bad arguments come back as {"error": ...} so the model can recover, and the
failure is visible in the trace instead of crashing a run.
"""

from __future__ import annotations

from typing import Any

from optionverify.calc import contract_calc
from optionverify.contexts.bm25 import MemoIndex
from optionverify.schemas import UNKNOWN, ContextItem

SNIPPET_CHARS = 240

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_memos",
            "description": "Keyword search over OCC information memos. Returns ids and snippets.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_memo",
            "description": "Return the full text of a memo by source_id.",
            "parameters": {
                "type": "object",
                "properties": {"source_id": {"type": "string"}},
                "required": ["source_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjusted_strike",
            "description": "Exact adjusted strike. rule is the memo's rule: 'divide by N', "
            "'reduce by D', or 'none'.",
            "parameters": {
                "type": "object",
                "properties": {"strike": {"type": "number"}, "rule": {"type": "string"}},
                "required": ["strike", "rule"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjusted_contracts",
            "description": "Contracts held after the adjustment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contracts": {"type": "number"},
                    "contracts_per_original": {"type": "number"},
                },
                "required": ["contracts", "contracts_per_original"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "position_shares",
            "description": "Total shares a position delivers after the adjustment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contracts": {"type": "number"},
                    "contracts_per_original": {"type": "number"},
                    "deliverable_shares": {"type": "number"},
                },
                "required": ["contracts", "contracts_per_original", "deliverable_shares"],
            },
        },
    },
]

CALCULATOR_TOOLS = {"adjusted_strike", "adjusted_contracts", "position_shares"}


def _num(args: dict[str, Any], key: str) -> float:
    v = args[key]
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise TypeError(f"{key} must be a number, got {v!r}")
    return v


class ToolBox:
    """Executes tool calls. Holds the BM25 index and the memo texts; nothing else."""

    def __init__(self, texts: dict[str, str], index: MemoIndex | None = None) -> None:
        self.texts = texts
        self.index = index or MemoIndex(texts)

    def search_memos(self, query: str, k: int = 5) -> dict[str, Any]:
        hits = self.index.retrieve(query, max(1, min(int(k), 10)))
        return {
            "results": [
                {"source_id": i, "snippet": " ".join(self.texts[i].split())[:SNIPPET_CHARS]}
                for i in hits
            ]
        }

    def read_memo(self, source_id: str) -> dict[str, Any]:
        if source_id not in self.texts:
            return {"error": f"unknown source_id {source_id!r}"}
        return {"source_id": source_id, "text": self.texts[source_id]}

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "search_memos":
                return self.search_memos(str(args["query"]), int(args.get("k", 5)))
            if name == "read_memo":
                return self.read_memo(str(args["source_id"]))
            if name == "adjusted_strike":
                value = contract_calc.strike_from_rule(_num(args, "strike"), str(args["rule"]))
            elif name == "adjusted_contracts":
                value = contract_calc.contracts_from_ratio(
                    _num(args, "contracts"), _num(args, "contracts_per_original")
                )
            elif name == "position_shares":
                value = contract_calc.shares_from_position(
                    contract_calc.contracts_from_ratio(
                        _num(args, "contracts"), _num(args, "contracts_per_original")
                    ),
                    _num(args, "deliverable_shares"),
                )
            else:
                return {"error": f"unknown tool {name!r}"}
        except (KeyError, TypeError, ValueError) as exc:
            return {"error": f"bad arguments for {name}: {exc}"}
        if value == UNKNOWN:
            return {"error": "inputs do not give a valid result", "result": UNKNOWN}
        return {"result": value}

    def as_context(self, source_id: str) -> ContextItem | None:
        text = self.texts.get(source_id)
        return ContextItem(source_id=source_id, text=text) if text is not None else None
