"""OptionVerify as an MCP server: memo search, memo-grounded position math, and answer checks.

    uv sync --extra mcp
    uv run ov mcp-serve                       # stdio; started by an MCP client, not by hand
    claude mcp add -s user optionverify -- \
        uv run --extra mcp --directory /path/to/option-verify ov mcp-serve

Tools (all read-only; the same code paths as the experiments, nothing re-implemented):
  list_memos         the authentic OCC memos (ticker, event type, dates) from data/events.csv
  search_memos       BM25 over every memo, authentic and distractor (the E1 retriever)
  read_memo          full memo text
  memo_terms         every contract term V2's extractor reads from a memo; terms the memo does
                     not state, or states two ways, come back UNKNOWN
  adjust_position    a position's new contracts, strike and shares, from the memo's own terms
                     (read with V2's extractor) and the exact calculator; the model supplies
                     only the position, never the ratio, divisor or deliverable
  check_answer       V2 typed check (and V1 when a quote is given) of one named memo term
  adjusted_strike / adjusted_contracts / position_shares
                     the bare calculator, for when the inputs are already known

A demo surface, not part of any experiment. Like the agent, it never reads labels or the
answer key: a checker tests support in the cited memo, not truth.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from optionverify.agent.tools import ToolBox
from optionverify.calc import contract_calc
from optionverify.contexts.build import load_corpus
from optionverify.memo_fields import extract_fields
from optionverify.parsing.parse_output import normalize_answer
from optionverify.schemas import UNKNOWN, ContextItem, FieldName
from optionverify.verify.quote_check import quote_check
from optionverify.verify.typed_verifier import typed_check

INSTRUCTIONS = (
    "Tools for OCC information memos on stock splits and dividends. Find a memo with "
    "search_memos or list_memos. To describe or summarize a memo, start from memo_terms (the "
    "contract terms read out of the memo) and use read_memo for context; state a term the tool "
    "gives as UNKNOWN as not confirmed. For what happens to a position "
    "(contracts, strike, shares), call adjust_position: it reads the terms from the memo "
    "itself, so do not work out ratios or contract counts yourself. Before stating a single "
    "contract term, call check_answer with the matching `term`. If a tool returns UNKNOWN or "
    "withholds, say so instead of filling the gap from memory."
)
READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

Term = Literal[
    "adjustment_ratio", "new_deliverable_shares", "cash_in_lieu", "strike_changes",
    "strike_divisor_or_reduction", "new_multiplier", "contracts_per_original",
    "new_option_symbol", "effective_date",
]  # fmt: skip


def _known(value: Any) -> bool:
    return value is not None and value != UNKNOWN


def position_from_memo(text: str, contracts: float, strike: float | None = None) -> dict[str, Any]:
    """New contracts, strike, deliverable and shares for a position, from the memo's terms.
    A term the memo does not state, or states two ways, gives UNKNOWN with a note."""
    ex = extract_fields(text)
    per = ex.get(FieldName.CONTRACTS_PER_ORIGINAL)
    rule = ex.get(FieldName.STRIKE_DIVISOR_OR_REDUCTION)
    deliverable = ex.get(FieldName.NEW_DELIVERABLE_SHARES)
    notes = []
    for name, value in ((FieldName.CONTRACTS_PER_ORIGINAL, per),
                        (FieldName.STRIKE_DIVISOR_OR_REDUCTION, rule),
                        (FieldName.NEW_DELIVERABLE_SHARES, deliverable)):  # fmt: skip
        if name in ex.conflicts:
            notes.append(f"memo states {name.value} two ways; not used")
        elif value is None:
            notes.append(f"memo does not state {name.value}")
    if ex.get(FieldName.CASH_IN_LIEU) is True:
        notes.append("memo mentions cash in lieu of fractional shares; settlement has a cash part")

    new_contracts = contract_calc.contracts_from_ratio(contracts, per) if _known(per) else UNKNOWN
    new_strike: Any = None
    if strike is not None:
        new_strike = contract_calc.strike_from_rule(strike, rule) if _known(rule) else UNKNOWN
    shares = (
        contract_calc.shares_from_position(new_contracts, deliverable)
        if _known(new_contracts) and _known(deliverable)
        else UNKNOWN
    )
    used = (
        FieldName.ADJUSTMENT_RATIO,
        FieldName.CONTRACTS_PER_ORIGINAL,
        FieldName.STRIKE_DIVISOR_OR_REDUCTION,
        FieldName.NEW_DELIVERABLE_SHARES,
        FieldName.EFFECTIVE_DATE,
    )
    terms = {n.value: ex.get(n) for n in used}
    return {
        "memo_terms_used": {k: (v if v is not None else UNKNOWN) for k, v in terms.items()},
        "new_contracts": new_contracts,
        "new_strike": new_strike,
        "deliverable_per_contract": deliverable if _known(deliverable) else UNKNOWN,
        "position_shares": shares,
        "notes": notes,
    }


def build_server(data_dir: Path = Path("data")) -> MCPServer:
    texts = load_corpus(data_dir).texts
    box = ToolBox(texts)
    with (data_dir / "events.csv").open(newline="", encoding="utf-8") as f:
        events = [
            {k: r[k] for k in ("memo_id", "ticker", "issuer", "event_type", "memo_date",
                               "effective_date")}
            for r in csv.DictReader(f)
        ]  # fmt: skip

    event_of = {e["memo_id"]: e for e in events}
    server = MCPServer("optionverify", instructions=INSTRUCTIONS, version="1.2")

    def unknown_memo(memo_id: str) -> dict[str, Any] | None:
        return None if memo_id in texts else {"error": f"unknown memo id {memo_id!r}"}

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
    def memo_terms(memo_id: str) -> dict[str, Any]:
        """All contract terms read out of one memo: adjustment ratio, deliverable shares,
        cash in lieu, whether strikes change, strike rule, multiplier, contracts per original
        (the memo's "Contract Multiplier"), new symbol and effective date. Start any summary of
        a memo here. UNKNOWN means not confirmed: the memo does not state it, or states it two
        ways (listed in `stated_two_ways`)."""
        if err := unknown_memo(memo_id):
            return err
        ex = extract_fields(texts[memo_id])
        terms = {n.value: v if (v := ex.get(n)) is not None else UNKNOWN for n in FieldName}
        return {
            "memo_id": memo_id,
            "event": event_of.get(memo_id),  # None for a look-alike (distractor) memo
            "terms": terms,
            "stated_two_ways": sorted(n.value for n in ex.conflicts),
        }

    @server.tool(annotations=READ_ONLY)
    def adjust_position(
        memo_id: str, contracts: float, strike: float | None = None
    ) -> dict[str, Any]:
        """What a position becomes under a memo: new contract count, new strike (if `strike`
        is given), deliverable shares per contract and total shares. The ratio, strike rule and
        deliverable are read from the memo, not supplied by you; anything the memo does not
        state cleanly comes back UNKNOWN with a note. Use this for any position question."""
        if err := unknown_memo(memo_id):
            return err
        return {"memo_id": memo_id, **position_from_memo(texts[memo_id], contracts, strike)}

    @server.tool(annotations=READ_ONLY)
    def check_answer(
        term: Term,
        answer: str | float | bool,
        source_id: str,
        question: str = "",
        quote: str | None = None,
    ) -> dict[str, Any]:
        """Check one contract term against the memo it cites. `term` names what the answer is:
        adjustment_ratio ("10-for-1"), new_deliverable_shares (100), cash_in_lieu (true/false),
        strike_changes (true/false), strike_divisor_or_reduction ("divide by 10", "reduce by 5",
        "none"), new_multiplier (100), contracts_per_original (10), new_option_symbol ("GE1"),
        effective_date ("2024-06-10"). Pass the bare value. V2 re-reads that term from the memo.
        V1 runs only if `quote` is the exact memo sentence the answer comes from. For position
        math (new strike, contracts, shares) use adjust_position instead."""
        if err := unknown_memo(source_id):
            return err
        field = FieldName(term)
        docs = [ContextItem(source_id=source_id, text=texts[source_id])]
        value = normalize_answer(answer, field)
        v2 = typed_check(value, source_id, docs, question=question or term, field_=field)
        out: dict[str, Any] = {"term": term, "answer": value,
                               "v2": {"keep": v2.keep, "reason": v2.reason}}  # fmt: skip
        if quote:
            v1 = quote_check(value, source_id, quote, docs, field=field, question=question or None)
            out["v1"] = {"keep": v1.keep, "reason": v1.reason}
        else:
            out["v1"] = {"skipped": "no quote given; V1 needs the exact memo sentence"}
        return out

    @server.tool(annotations=READ_ONLY)
    def adjusted_strike(
        strike: float, divisor: float | None = None, reduction: float | None = None
    ) -> dict[str, Any]:
        """New strike from a known rule: give exactly one of `divisor` (strike / divisor, e.g.
        10 for a 10-for-1 split) or `reduction` (strike - amount, e.g. 5 for a $5 special
        dividend). Prefer adjust_position, which reads the rule from the memo."""
        if (divisor is None) == (reduction is None):
            return {"error": "give exactly one of divisor or reduction"}
        rule = f"divide by {divisor:g}" if divisor is not None else f"reduce by {reduction:g}"
        result = contract_calc.strike_from_rule(strike, rule)
        if result == UNKNOWN:
            return {"error": f"no valid strike for {strike} with {rule}", "result": UNKNOWN}
        return {"rule": rule, "result": result}

    @server.tool(annotations=READ_ONLY)
    def adjusted_contracts(contracts: float, contracts_per_original: float) -> dict[str, Any]:
        """Contracts after the adjustment, given how many each original becomes (the memo's
        "Contract Multiplier"). Prefer adjust_position, which reads that from the memo."""
        return box.dispatch("adjusted_contracts", {
            "contracts": contracts, "contracts_per_original": contracts_per_original})  # fmt: skip

    @server.tool(annotations=READ_ONLY)
    def position_shares(
        contracts: float, contracts_per_original: float, deliverable_shares: float
    ) -> dict[str, Any]:
        """Shares deliverable by a whole position. Prefer adjust_position."""
        return box.dispatch("position_shares", {
            "contracts": contracts, "contracts_per_original": contracts_per_original,
            "deliverable_shares": deliverable_shares})  # fmt: skip

    return server
