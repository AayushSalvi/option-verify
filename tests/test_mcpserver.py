"""MCP server: tools in-process, and one real stdio session through the MCP client."""

import asyncio
import json
import sys

import pytest

pytest.importorskip("mcp.server.mcpserver")

from conftest import REPO_ROOT  # noqa: E402
from optionverify.mcpserver.server import build_server  # noqa: E402

DATA = REPO_ROOT / "data"
ROL_Q = ("After the adjustment for the ROL stock split announced in January 2015, how many "
         "shares does each adjusted contract deliver?")  # fmt: skip
TOOLS = {"list_memos", "search_memos", "read_memo", "memo_terms", "adjust_position",
         "adjusted_strike", "adjusted_contracts", "position_shares", "check_answer"}  # fmt: skip


@pytest.fixture(scope="module")
def server():
    return build_server(DATA)


def call(server, name, args):
    result = asyncio.run(server.call_tool(name, args))
    assert not result.is_error, result
    return result.structured_content


def test_tools_are_listed_and_read_only(server):
    tools = asyncio.run(server.list_tools())
    assert {t.name for t in tools} == TOOLS
    assert all(t.annotations.read_only_hint for t in tools)


def test_memo_tools(server):
    rol = call(server, "list_memos", {"ticker": "rol"})["result"]
    assert [m["memo_id"] for m in rol] == ["36337"] and rol[0]["event_type"] == "split_nonstandard"
    hits = call(server, "search_memos", {"query": ROL_Q, "k": 3})["results"]
    assert len(hits) == 3 and "36337" in [h["source_id"] for h in hits]
    assert "Rollins" in call(server, "read_memo", {"source_id": "36337"})["text"]
    assert "error" in call(server, "read_memo", {"source_id": "nope"})


def test_memo_terms_reads_every_term(server):
    """The term a live summary got wrong (AMZN contracts per original) is in the output."""
    amzn = call(server, "memo_terms", {"memo_id": "50496"})
    assert amzn["event"]["ticker"] == "AMZN" and amzn["stated_two_ways"] == []
    assert amzn["terms"]["contracts_per_original"] == 20
    assert amzn["terms"]["strike_divisor_or_reduction"] == "divide by 20"
    assert set(amzn["terms"]) == {
        "adjustment_ratio", "new_deliverable_shares", "cash_in_lieu", "strike_changes",
        "strike_divisor_or_reduction", "new_multiplier", "contracts_per_original",
        "new_option_symbol", "effective_date",
    }  # fmt: skip
    ge = call(server, "memo_terms", {"memo_id": "48921"})
    assert ge["terms"]["new_deliverable_shares"] == "UNKNOWN"
    assert ge["stated_two_ways"] == ["new_deliverable_shares"]
    look_alike = call(server, "memo_terms", {"memo_id": "43914"})
    assert look_alike["event"] is None and "terms" in look_alike
    assert "error" in call(server, "memo_terms", {"memo_id": "x"})


def test_calculator_tools(server):
    assert call(server, "adjusted_strike", {"strike": 1000, "divisor": 10})["result"] == 100.0
    assert call(server, "adjusted_strike", {"strike": 150, "reduction": 5})["result"] == 145.0
    assert "error" in call(server, "adjusted_strike", {"strike": 150})
    assert "error" in call(server, "adjusted_strike", {"strike": 150, "divisor": 2, "reduction": 1})
    assert "error" in call(server, "adjusted_strike", {"strike": 3, "reduction": 5})
    two = {"contracts": 10, "contracts_per_original": 2}
    assert call(server, "adjusted_contracts", two) == {"result": 20}
    args = {"contracts": 10, "contracts_per_original": 1, "deliverable_shares": 150}
    assert call(server, "position_shares", args) == {"result": 1500}


def test_adjust_position_reads_the_terms_from_the_memo(server):
    """The NVDA case a live session got wrong (3 contracts, 300 shares): the memo's contract
    multiplier is 10, so 3 contracts at $1,000 become 30 at $100, delivering 3,000 shares."""
    nvda = call(server, "adjust_position", {"memo_id": "54623", "contracts": 3, "strike": 1000})
    assert (nvda["new_contracts"], nvda["new_strike"], nvda["position_shares"]) == (30, 100.0, 3000)
    assert nvda["memo_terms_used"]["contracts_per_original"] == 10 and nvda["notes"] == []
    cost = call(server, "adjust_position", {"memo_id": "36159", "contracts": 1, "strike": 150})
    assert cost["new_strike"] == 145.0 and cost["position_shares"] == 100
    no_strike = call(server, "adjust_position", {"memo_id": "54623", "contracts": 1})
    assert no_strike["new_strike"] is None and no_strike["new_contracts"] == 10


def test_adjust_position_says_unknown_instead_of_guessing(server):
    ge = call(server, "adjust_position", {"memo_id": "48921", "contracts": 2, "strike": 100})
    assert ge["deliverable_per_contract"] == "UNKNOWN" and ge["position_shares"] == "UNKNOWN"
    assert any("two ways" in n for n in ge["notes"]) and any("cash" in n for n in ge["notes"])
    assert ge["new_contracts"] == 2 and ge["new_strike"] == 100.0  # strike divisor 1
    pgr = call(server, "adjust_position", {"memo_id": "48057", "contracts": 5})
    assert pgr["position_shares"] == "UNKNOWN"
    assert "memo does not state new_deliverable_shares" in pgr["notes"]
    assert "error" in call(server, "adjust_position", {"memo_id": "x", "contracts": 1})


@pytest.mark.parametrize(
    "term, answer, source, keep",
    [
        ("new_deliverable_shares", "150", "36337", True),
        ("new_deliverable_shares", "100 AMZN common shares", "50496", True),
        ("strike_divisor_or_reduction", "divided by 20", "50496", True),
        ("strike_changes", "No, there was no adjustment", "48057", True),
        ("strike_divisor_or_reduction", "none", "48921", True),
        ("new_deliverable_shares", 200, "36337", False),
        ("contracts_per_original", 1, "54623", False),
        ("strike_divisor_or_reduction", "reduce by 7", "36159", False),
        ("adjustment_ratio", "2-for-1", "54623", False),
    ],
)  # fmt: skip
def test_check_answer_by_named_term(server, term, answer, source, keep):
    """The answers a live session saw rejected for the wrong reason now pass; wrong ones fail
    with the memo's value in the reason."""
    r = call(server, "check_answer", {"term": term, "answer": answer, "source_id": source})
    assert r["v2"]["keep"] is keep, r
    if not keep:
        assert "contradicts memo" in r["v2"]["reason"]
    assert "skipped" in r["v1"]


def test_check_answer_runs_v1_only_with_a_quote(server):
    args = {"term": "strike_divisor_or_reduction", "answer": "reduce by 5", "source_id": "36159"}
    quoted = call(
        server, "check_answer", {**args, "quote": "Strike prices will be reduced by 5.00."}
    )
    assert quoted["v1"] == {"keep": True, "reason": "supported"} and quoted["v2"]["keep"]
    made_up = call(server, "check_answer", {**args, "quote": "Strikes drop by five dollars."})
    assert made_up["v1"]["keep"] is False
    assert "error" in call(server, "check_answer", {**args, "source_id": "x"})


def test_unknown_term_is_rejected_with_the_valid_terms(server):
    from mcp.server.mcpserver.exceptions import ToolError

    bad = {"term": "magic", "answer": 1, "source_id": "36337"}
    with pytest.raises(ToolError, match="new_deliverable_shares"):  # the message lists them
        asyncio.run(server.call_tool("check_answer", bad))


def test_stdio_session_like_an_mcp_client():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "optionverify.cli", "mcp-serve", "--data-dir", str(DATA)],
    )

    async def session():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            res = await s.call_tool("adjusted_strike", {"strike": 90, "divisor": 3})
            return names, res

    names, res = asyncio.run(asyncio.wait_for(session(), timeout=60))
    assert names == TOOLS
    assert not res.is_error and json.loads(res.content[0].text)["result"] == 30.0
