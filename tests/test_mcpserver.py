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
TOOLS = {"list_memos", "search_memos", "read_memo", "adjusted_strike", "adjusted_contracts",
         "position_shares", "check_answer"}  # fmt: skip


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


def test_calculator_tools(server):
    assert call(server, "adjusted_strike", {"strike": 150, "rule": "divide by 2"}) == {
        "result": 75.0
    }
    assert call(server, "adjusted_contracts",
                {"contracts": 10, "contracts_per_original": 2}) == {"result": 20}  # fmt: skip
    args = {"contracts": 10, "contracts_per_original": 1, "deliverable_shares": 150}
    shares = call(server, "position_shares", args)
    assert shares == {"result": 1500}
    assert "error" in call(server, "adjusted_strike", {"strike": 150, "rule": "magic"})


def test_check_answer_keeps_supported_and_withholds_contradicted(server):
    ok = call(server, "check_answer", {"question": ROL_Q, "answer": "150", "source_id": "36337"})
    assert ok["v2"]["keep"] and ok["answer"] == 150
    bad = call(server, "check_answer", {"question": ROL_Q, "answer": 200, "source_id": "36337"})
    assert not bad["v2"]["keep"] and not bad["v1"]["keep"]
    assert "error" in call(server, "check_answer",
                           {"question": ROL_Q, "answer": 1, "source_id": "x"})  # fmt: skip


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
            res = await s.call_tool("adjusted_strike", {"strike": 90, "rule": "divide by 3"})
            return names, res

    names, res = asyncio.run(asyncio.wait_for(session(), timeout=60))
    assert names == TOOLS
    assert not res.is_error and json.loads(res.content[0].text) == {"result": 30.0}
