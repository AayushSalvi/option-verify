"""Agent extension: the graph, tools and V1 verifier, driven by a scripted model (no server)."""

import json

import pytest

pytest.importorskip("langgraph")

from conftest import FIXTURES  # noqa: E402
from optionverify.agent.graph import build_graph  # noqa: E402
from optionverify.agent.llm import AssistantMessage, ToolCall, parse_tool_calls  # noqa: E402
from optionverify.agent.run import run_agent  # noqa: E402
from optionverify.agent.tools import TOOL_SCHEMAS, ToolBox  # noqa: E402
from optionverify.agent.trace import JsonlTracer  # noqa: E402
from optionverify.schemas import UNKNOWN, ContextItem  # noqa: E402
from optionverify.verify.quote_check import quote_check  # noqa: E402

TEXTS = {p.stem: p.read_text(encoding="utf-8") for p in (FIXTURES / "text").glob("F*.txt")}
# BM25 needs a corpus big enough for term statistics to mean anything.
TEXTS |= {
    f"G{i}": f"Merger memo {i}: Company{i} acquired by Buyer{i} for cash. Symbol G{i} delisted."
    for i in range(8)
}
Q_SHARES = "After the ABCD stock split, how many shares does one ABCD option contract deliver?"
QUOTE_150 = "New Deliverable Per Contract: 150 ABCD Industries Corp. Common Shares"
QUOTE_DIV2 = "Strike prices will be divided by 2."


class ScriptedLLM:
    """Plays back a fixed list of replies and records what it was shown."""

    def __init__(self, *replies: AssistantMessage):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def chat(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        assert tools == TOOL_SCHEMAS
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def final(answer, source_id=None, quote=None) -> AssistantMessage:
    return AssistantMessage(json.dumps({"answer": answer, "source_id": source_id, "quote": quote}))


def call(name, **args) -> AssistantMessage:
    return AssistantMessage(None, [ToolCall(id=f"c-{name}", name=name, arguments=args)])


@pytest.fixture
def toolbox() -> ToolBox:
    return ToolBox(TEXTS)


def run(llm, toolbox, question=Q_SHARES, **kw):
    return run_agent(question, llm, toolbox, root=FIXTURES.parents[1], **kw)


def content(result) -> dict:
    return json.loads(result["content"])


# --- graph -----------------------------------------------------------------------------------


def test_supported_answer_is_kept(toolbox):
    r = run(ScriptedLLM(final(150, "F0002", QUOTE_150)), toolbox)
    assert r["status"] == "kept" and content(r)["answer"] == 150
    assert r["steps"] == 0 and r["tool_calls"] == []


def test_made_up_quote_is_withheld_not_replaced(toolbox):
    r = run(ScriptedLLM(final(150, "F0002", "The deliverable is 150 shares, trust me.")), toolbox)
    assert r["status"] == "withheld" and content(r) == {
        "answer": UNKNOWN,
        "source_id": None,
        "quote": None,
    }
    assert "quote not found" in r["reason"]


def test_correct_quote_with_wrong_value_is_withheld(toolbox):
    r = run(ScriptedLLM(final(100, "F0002", QUOTE_150)), toolbox)
    assert r["status"] == "withheld" and "value not in quote" in r["reason"]


def test_explicit_abstention_passes_through(toolbox):
    r = run(ScriptedLLM(final("unknown")), toolbox)
    assert r["status"] == "abstained" and content(r)["answer"] == UNKNOWN


def test_calculator_result_is_trusted_and_logged(toolbox):
    llm = ScriptedLLM(
        call("adjusted_strike", strike=150, rule="divide by 2"),
        final(75.0, "F0001", QUOTE_DIV2),
    )
    r = run(llm, toolbox, "A XYZ call had a $150 strike before the 2-for-1 split. New strike?")
    assert r["status"] == "kept" and content(r)["answer"] == 75.0
    assert r["steps"] == 1 and r["tool_calls"][0]["name"] == "adjusted_strike"
    tool_msg = llm.seen[1][-1]  # what the model saw after the call
    assert tool_msg["role"] == "tool" and json.loads(tool_msg["content"]) == {"result": 75.0}


def test_value_the_calculator_did_not_produce_is_not_trusted(toolbox):
    llm = ScriptedLLM(
        call("adjusted_strike", strike=150, rule="divide by 2"),
        final(74.0, "F0001", QUOTE_DIV2),  # model "corrected" the tool output by hand
    )
    r = run(llm, toolbox, "A XYZ call had a $150 strike before the 2-for-1 split. New strike?")
    assert r["status"] == "withheld"


def test_read_memo_extends_the_context_the_verifier_checks(toolbox):
    graph_kw = dict(system_prompt="sys", top_k=1)
    # With top_k=1 only the best match is shown; citing the other memo needs read_memo.
    cited_unread = ScriptedLLM(final(150, "F0002", QUOTE_150))
    g = build_graph(cited_unread, toolbox, **graph_kw)
    out = g.invoke({"question": "XYZ 2-for-1 stock split strike divided"})
    assert out["status"] == "withheld" and "not in context" in out["reason"]

    read_first = ScriptedLLM(call("read_memo", source_id="F0002"), final(150, "F0002", QUOTE_150))
    out = build_graph(read_first, toolbox, **graph_kw).invoke(
        {"question": "XYZ 2-for-1 stock split strike divided"}
    )
    assert out["status"] == "kept" and [d.source_id for d in out["docs"]][-1] == "F0002"


def test_unparseable_final_answer_is_kept_raw_so_the_scorer_can_label_it(toolbox):
    r = run(ScriptedLLM(AssistantMessage("I think it is 150 shares.")), toolbox)
    assert r["status"] == "unparsed" and r["content"] == "I think it is 150 shares."


def test_truncation_style_empty_reply_is_unparsed(toolbox):
    r = run(ScriptedLLM(AssistantMessage("")), toolbox)
    assert r["status"] == "unparsed"


def test_runaway_tool_loop_stops_at_max_steps(toolbox):
    llm = ScriptedLLM(call("search_memos", query="split"))  # repeats forever
    g = build_graph(llm, toolbox, "sys", max_steps=3)
    out = g.invoke({"question": Q_SHARES})
    assert out["status"] == "max_steps" and out["steps"] == 3
    assert json.loads(out["content"])["answer"] == UNKNOWN


def test_bad_tool_arguments_do_not_crash_the_run(toolbox):
    llm = ScriptedLLM(call("adjusted_strike", strike="lots"), final("unknown"))
    r = run(llm, toolbox)
    assert r["status"] == "abstained"
    err = json.loads(llm.seen[1][-1]["content"])
    assert "error" in err


def test_trace_records_every_node(toolbox, tmp_path):
    trace = tmp_path / "t.jsonl"
    llm = ScriptedLLM(call("search_memos", query="split"), final(150, "F0002", QUOTE_150))
    run(llm, toolbox, tracer=JsonlTracer(trace, "run-1"))
    nodes = [json.loads(line)["node"] for line in trace.read_text().splitlines()]
    assert nodes == ["retrieve", "agent", "tools", "agent", "verify"]


def test_agent_output_is_scorable_by_the_existing_scorer(toolbox):
    from conftest import read_jsonl
    from optionverify.schemas import Answer, CorrectnessLabel, Question
    from optionverify.scoring.score import score_row

    q = Question.model_validate(read_jsonl(FIXTURES / "questions.jsonl")[2])  # E902-Q1, gold 150
    a = Answer.model_validate(read_jsonl(FIXTURES / "answers.jsonl")[2])
    r = run(ScriptedLLM(final(150, "F0002", QUOTE_150)), toolbox, q.text)
    row = {
        "run_id": "agent", "question_id": q.question_id, "event_id": q.event_id, "model": "agent",
        "think": False, "seed": 0, "condition": "agent", "content": r["content"],
        "finish_reason": "stop", "error": None,
    }  # fmt: skip
    ctx = [ContextItem(source_id=i, text=TEXTS[i]) for i in r["context_source_ids"]]
    assert score_row(row, q, a, ctx)["correctness"] == CorrectnessLabel.CORRECT


# --- tools and V1 ----------------------------------------------------------------------------


def test_calculator_tools_match_the_phase5_calculator(toolbox):
    assert toolbox.dispatch("adjusted_strike", {"strike": 60, "rule": "divide by 1.5"}) == {
        "result": 40.0
    }
    assert toolbox.dispatch("adjusted_strike", {"strike": 100, "rule": "reduce by 5"}) == {
        "result": 95.0
    }
    assert toolbox.dispatch(
        "adjusted_contracts", {"contracts": 3, "contracts_per_original": 2}
    ) == {"result": 6}
    args = {"contracts": 3, "contracts_per_original": 1, "deliverable_shares": 150}
    assert toolbox.dispatch("position_shares", args) == {"result": 450}


def test_tools_report_errors_instead_of_raising(toolbox):
    assert "error" in toolbox.dispatch("nope", {})
    assert "error" in toolbox.dispatch("read_memo", {"source_id": "missing"})
    assert "error" in toolbox.dispatch("adjusted_strike", {"strike": 5, "rule": "reduce by 9"})
    assert "error" in toolbox.dispatch("adjusted_strike", {"strike": True, "rule": "none"})
    assert "error" in toolbox.dispatch("read_memo", {})


def test_search_returns_ranked_ids_and_snippets(toolbox):
    res = toolbox.dispatch("search_memos", {"query": "ABCD 3-for-2 stock split", "k": 2})
    assert res["results"][0]["source_id"] == "F0002" and len(res["results"]) == 2
    assert len(res["results"][0]["snippet"]) <= 240


def test_parse_tool_calls_survives_malformed_arguments():
    class Fn:
        def __init__(self, name, arguments):
            self.name, self.arguments = name, arguments

    class Raw:
        def __init__(self, id, fn):
            self.id, self.function = id, fn

    calls = parse_tool_calls(
        [Raw("1", Fn("a", '{"x": 1}')), Raw("2", Fn("b", "{oops")), Raw("3", Fn("c", "[1]"))]
    )
    assert calls[0].arguments == {"x": 1}
    assert calls[1].arguments == {"__invalid__": "{oops"}
    assert calls[2].arguments == {"__invalid__": "[1]"}


def test_quote_check_v1_decisions():
    ctx = [ContextItem(source_id="F0002", text=TEXTS["F0002"])]
    ok = quote_check(150, "F0002", QUOTE_150, ctx)
    assert ok.keep
    assert not quote_check(150, None, QUOTE_150, ctx).keep
    assert not quote_check(150, "F0001", QUOTE_150, ctx).keep
    assert not quote_check(150, "F0002", "invented sentence entirely", ctx).keep
    assert not quote_check(100, "F0002", QUOTE_150, ctx).keep
    assert quote_check(UNKNOWN, None, None, ctx).keep  # abstention needs no proof
    assert quote_check(75.0, "F0002", QUOTE_150, ctx, computed_values=[75.0]).keep
