"""OptionVerify as an MCP server: memo search, the exact calculator, and the answer checkers.

    uv sync --extra mcp
    uv run ov mcp-serve                       # stdio; started by an MCP client, not by hand
    claude mcp add optionverify -- uv run --directory /path/to/option-verify ov mcp-serve

Tools (all read-only; the same code paths as the experiments, nothing re-implemented):
  list_memos         the authentic OCC memos (ticker, event type, dates) from data/events.csv
  search_memos       BM25 over every memo, authentic and distractor (the E1 retriever)
  read_memo          full memo text
  adjusted_strike / adjusted_contracts / position_shares
                     the deterministic calculator (calc/contract_calc.py via the agent toolbox)
  check_answer       V2 typed check and V1 quote check of an answer against the memo it cites

A demo surface, not part of any experiment. Like the agent, it never reads labels or the
answer key: a checker tests support in the cited memo, not truth.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from optionverify.agent.tools import ToolBox
from optionverify.contexts.build import load_corpus
from optionverify.parsing.parse_output import normalize_answer
from optionverify.schemas import ContextItem
from optionverify.verify.quote_check import quote_check
from optionverify.verify.typed_verifier import typed_check

INSTRUCTIONS = (
    "Tools for OCC information memos on stock splits and special dividends. Find a memo with "
    "search_memos or list_memos and read it with read_memo. Compute adjusted strikes, contract "
    "counts and position shares with the calculator tools rather than by hand. Before stating "
    "a contract term, call check_answer with the memo you rely on; if it withholds, say so."
)
READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)


def build_server(data_dir: Path = Path("data")) -> MCPServer:
    texts = load_corpus(data_dir).texts
    box = ToolBox(texts)
    with (data_dir / "events.csv").open(newline="", encoding="utf-8") as f:
        events = [
            {k: r[k] for k in ("memo_id", "ticker", "issuer", "event_type", "memo_date",
                               "effective_date")}
            for r in csv.DictReader(f)
        ]  # fmt: skip

    server = MCPServer("optionverify", instructions=INSTRUCTIONS, version="1.0")

    @server.tool(annotations=READ_ONLY)
    def list_memos(ticker: str | None = None) -> list[dict[str, str]]:
        """List the authentic OCC memos in the corpus, optionally for one ticker."""
        return [e for e in events if ticker is None or e["ticker"].upper() == ticker.upper()]

    @server.tool(annotations=READ_ONLY)
    def search_memos(query: str, k: int = 5) -> dict[str, Any]:
        """BM25 search over every memo (authentic and look-alike). Returns ids and snippets."""
        return box.search_memos(query, k)

    @server.tool(annotations=READ_ONLY)
    def read_memo(source_id: str) -> dict[str, Any]:
        """Full text of one memo by its id (e.g. "36337")."""
        return box.read_memo(source_id)

    @server.tool(annotations=READ_ONLY)
    def adjusted_strike(strike: float, rule: str) -> dict[str, Any]:
        """Apply a memo's strike rule, e.g. rule="divide by 2" or "reduce by 5", to a strike."""
        return box.dispatch("adjusted_strike", {"strike": strike, "rule": rule})

    @server.tool(annotations=READ_ONLY)
    def adjusted_contracts(contracts: float, contracts_per_original: float) -> dict[str, Any]:
        """Contracts held after the adjustment, given how many each original becomes."""
        return box.dispatch("adjusted_contracts", {
            "contracts": contracts, "contracts_per_original": contracts_per_original})  # fmt: skip

    @server.tool(annotations=READ_ONLY)
    def position_shares(
        contracts: float, contracts_per_original: float, deliverable_shares: float
    ) -> dict[str, Any]:
        """Shares deliverable by a whole position after the adjustment."""
        return box.dispatch("position_shares", {
            "contracts": contracts, "contracts_per_original": contracts_per_original,
            "deliverable_shares": deliverable_shares})  # fmt: skip

    @server.tool(annotations=READ_ONLY)
    def check_answer(
        question: str, answer: str | float | bool, source_id: str, quote: str | None = None
    ) -> dict[str, Any]:
        """Check an answer against the memo it cites. V2 re-reads the memo's typed fields
        (and recomputes derived values); V1 needs `quote` to be in the memo and to state the
        answer. `keep: false` means the memo does not support the answer."""
        if source_id not in texts:
            return {"error": f"unknown source_id {source_id!r}"}
        docs = [ContextItem(source_id=source_id, text=texts[source_id])]
        value = normalize_answer(answer, None)
        v2 = typed_check(value, source_id, docs, question=question)
        v1 = quote_check(value, source_id, quote, docs, question=question)
        return {"answer": value, "v2": {"keep": v2.keep, "reason": v2.reason},
                "v1": {"keep": v1.keep, "reason": v1.reason}}  # fmt: skip

    return server
