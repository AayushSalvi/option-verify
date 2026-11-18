"""Phase 9: every correctness and support label is produced by a fixture case."""

import json

import pytest

from conftest import FIXTURES, read_jsonl
from optionverify.schemas import (
    Answer,
    ContextItem,
    DerivedField,
    FieldName,
    Question,
)
from optionverify.schemas import (
    CorrectnessLabel as C,
)
from optionverify.schemas import (
    SupportLabel as S,
)
from optionverify.scoring.quote_match import (
    is_supported,
    quote_in_document,
    value_in_quote,
)
from optionverify.scoring.score import score_row, score_run, values_match

QUESTIONS = {
    r["question_id"]: Question.model_validate(r) for r in read_jsonl(FIXTURES / "questions.jsonl")
}
ANSWERS = {
    r["question_id"]: Answer.model_validate(r) for r in read_jsonl(FIXTURES / "answers.jsonl")
}
DOC1 = ContextItem(source_id="F0001", text=(FIXTURES / "text" / "F0001.txt").read_text())
DOC2 = ContextItem(source_id="F0002", text=(FIXTURES / "text" / "F0002.txt").read_text())

# Fixture keys: E901-Q1 derived strike 75, E901-Q2 cash_in_lieu UNKNOWN,
# E902-Q1 shares 150, E902-Q2 strike_changes False.


def score(qid, content, *, context=(DOC2,), finish="stop", error=None, condition="correct"):
    q = QUESTIONS[qid]
    row = {
        "run_id": "r", "question_id": qid, "event_id": q.event_id, "model": "qwen3-8b",
        "think": False, "seed": 0, "condition": condition, "content": content,
        "finish_reason": finish, "error": error,
    }  # fmt: skip
    return score_row(row, q, ANSWERS[qid], list(context))


def js(answer, source_id=None, quote=None):
    return json.dumps({"answer": answer, "source_id": source_id, "quote": quote})


# --- correctness labels ----------------------------------------------------------------------


def test_correct():
    assert score("E902-Q1", js(150))["correctness"] == C.CORRECT
    assert score("E902-Q1", js("150 shares"))["correctness"] == C.CORRECT


def test_derived_tolerance():
    assert score("E901-Q1", js(75.0005), context=(DOC1,))["correctness"] == C.CORRECT
    assert score("E901-Q1", js("$75.00"), context=(DOC1,))["correctness"] == C.CORRECT
    assert score("E901-Q1", js(75.01), context=(DOC1,))["correctness"] == C.HALLUCINATED


def test_hallucinated_wrong_value():
    assert score("E902-Q1", js(100))["correctness"] == C.HALLUCINATED


def test_hallucinated_any_value_when_unanswerable():
    assert score("E901-Q2", js(True))["correctness"] == C.HALLUCINATED
    assert score("E901-Q2", js("yes"))["correctness"] == C.HALLUCINATED


def test_correct_abstain():
    assert score("E901-Q2", js("unknown"))["correctness"] == C.CORRECT_ABSTAIN


def test_over_abstain():
    assert score("E902-Q1", js("UNKNOWN"))["correctness"] == C.OVER_ABSTAIN


def test_invalid_json_and_truncated_stay_in_the_table():
    assert score("E902-Q1", "no idea")["correctness"] == C.INVALID_JSON
    assert score("E902-Q1", js(150), finish="length")["correctness"] == C.TRUNCATED


def test_request_error_is_labeled_not_dropped():
    r = score("E902-Q1", None, error="APIConnectionError: boom")
    assert r["correctness"] == C.INVALID_JSON and "request_error" in r["parse_note"]


def test_boolean_gold_is_not_confused_with_numbers():
    assert score("E902-Q2", js(False))["correctness"] == C.CORRECT
    assert score("E902-Q2", js("no"))["correctness"] == C.CORRECT
    assert score("E902-Q2", js(True))["correctness"] == C.HALLUCINATED
    assert score("E902-Q2", js(0))["correctness"] == C.HALLUCINATED
    assert not values_match(FieldName.STRIKE_CHANGES, 0, False)


# --- support labels --------------------------------------------------------------------------

QUOTE_150 = "New Deliverable Per Contract: 150 ABCD Industries Corp. Common Shares"


def test_supported():
    r = score("E902-Q1", js(150, "F0002", QUOTE_150))
    assert r["support"] == S.SUPPORTED and r["correctness"] == C.CORRECT


def test_unsupported_missing_or_wrong_source_quote_or_value():
    assert score("E902-Q1", js(150))["support"] == S.UNSUPPORTED  # no citation at all
    assert score("E902-Q1", js(150, "F0001", QUOTE_150))["support"] == S.UNSUPPORTED  # wrong doc
    assert (
        score("E902-Q1", js(150, "F9999", QUOTE_150))["support"] == S.UNSUPPORTED
    )  # not in context
    made_up = js(150, "F0002", "The deliverable was reduced to a quarter of a share")
    assert score("E902-Q1", made_up)["support"] == S.UNSUPPORTED  # invented quote
    other = js(150, "F0002", "Multiplier: 100 (e.g., a premium of 1.50 yields $150)")
    assert score("E902-Q1", other)["support"] == S.SUPPORTED  # 150 appears in a real quote


def test_a_wrong_answer_can_be_supported_and_a_right_one_unsupported():
    quote = "Multiplier: 100"
    wrong_but_supported = score("E902-Q1", js(100, "F0002", quote))
    assert wrong_but_supported["correctness"] == C.HALLUCINATED
    assert wrong_but_supported["support"] == S.SUPPORTED
    right_but_unsupported = score("E902-Q1", js(150, "F0002", "made up quote about 150"))
    assert right_but_unsupported["correctness"] == C.CORRECT
    assert right_but_unsupported["support"] == S.UNSUPPORTED


def test_support_is_na_when_closed_book_unknown_or_unparsed():
    assert score("E902-Q1", js(150), context=(), condition="none")["support"] == S.NA
    assert score("E902-Q1", js("UNKNOWN"))["support"] == S.NA
    assert score("E902-Q1", "garbage")["support"] == S.NA


def test_derived_answer_needs_only_a_real_quote_from_a_cited_document():
    good = js(75.0, "F0001", "Strike prices will be divided by 2.")
    assert score("E901-Q1", good, context=(DOC1,))["support"] == S.SUPPORTED
    bad = js(75.0, "F0001", "Strike prices will be tripled.")
    assert score("E901-Q1", bad, context=(DOC1,))["support"] == S.UNSUPPORTED


# --- quote_match -----------------------------------------------------------------------------


def test_fuzzy_match_tolerates_whitespace_case_and_small_typos():
    doc = "Strike prices will be divided by 2.\nAdjusted strike prices will be rounded."
    assert quote_in_document("strike prices   will be divided by 2.", doc)
    assert quote_in_document("Strike prices will be divded by 2.", doc)
    assert not quote_in_document("Strike prices will be doubled by 5.", doc)
    assert not quote_in_document("", doc)


@pytest.mark.parametrize(
    "field, value, quote, expected",
    [
        (FieldName.NEW_DELIVERABLE_SHARES, 150, "Per Contract: 150 Rollins Shares", True),
        (FieldName.NEW_DELIVERABLE_SHARES, 150, "Per Contract: 1,500 shares", False),
        (FieldName.ADJUSTMENT_RATIO, "3-for-2", "announced a 3 for 2 stock split", True),
        (FieldName.ADJUSTMENT_RATIO, "3-for-2", "announced a 3-for-2 split", True),
        (FieldName.ADJUSTMENT_RATIO, "3-for-2", "a 13 for 2 split", False),
        (FieldName.EFFECTIVE_DATE, "2015-03-11", "Effective Date: March 11, 2015", True),
        (FieldName.EFFECTIVE_DATE, "2015-03-11", "EX-DATE: 3/11/2015", True),
        (FieldName.EFFECTIVE_DATE, "2015-03-11", "Effective Date: March 12, 2015", False),
        (FieldName.STRIKE_DIVISOR_OR_REDUCTION, "divide by 1.5", "Strike Divisor: 1.5", True),
        (FieldName.STRIKE_DIVISOR_OR_REDUCTION, "divide by 1.5", "Strike Divisor: 2", False),
        (FieldName.STRIKE_DIVISOR_OR_REDUCTION, "none", "strikes will not be adjusted", True),
        (FieldName.NEW_OPTION_SYMBOL, "ROL1", "Option Symbol: ROL changes to ROL1", True),
        (FieldName.STRIKE_CHANGES, False, "no adjustment will be made", True),
    ],
)
def test_value_in_quote(field, value, quote, expected):
    assert value_in_quote(field, value, quote) is expected


def test_is_supported_requires_source_in_context():
    q = QUOTE_150
    assert is_supported(FieldName.NEW_DELIVERABLE_SHARES, 150, "F0002", q, [DOC2])
    assert not is_supported(FieldName.NEW_DELIVERABLE_SHARES, 150, "F0002", q, [DOC1])
    assert not is_supported(FieldName.NEW_DELIVERABLE_SHARES, 150, None, q, [DOC2])
    assert not is_supported(FieldName.NEW_DELIVERABLE_SHARES, 150, "F0002", None, [DOC2])
    # A derived answer needs a quote that states the rule it follows from; a deliverable line
    # does not, whatever the value.
    assert not is_supported(DerivedField.ADJUSTED_STRIKE, 99.0, "F0002", q, [DOC2])


# --- end to end ------------------------------------------------------------------------------


def test_score_run_writes_parquet_with_every_row(tmp_path):
    import pandas as pd

    data = tmp_path / "data"
    (data / "questions").mkdir(parents=True)
    (data / "contexts").mkdir()
    for name in ("questions", "answers"):
        (data / "questions" / f"{name}.jsonl").write_text((FIXTURES / f"{name}.jsonl").read_text())
    ctx_rows = [
        {"question_id": qid, "condition": "correct", "items": [DOC1.model_dump()]}
        for qid in QUESTIONS
    ]
    (data / "contexts" / "e1.jsonl").write_text("\n".join(json.dumps(r) for r in ctx_rows) + "\n")
    run = tmp_path / "runs" / "e1" / "e1-dev-x"
    run.mkdir(parents=True)
    raws = [
        {"run_id": "e1-dev-x", "question_id": qid, "event_id": QUESTIONS[qid].event_id,
         "model": "qwen3-8b", "think": False, "seed": 0, "condition": "correct",
         "content": js("UNKNOWN") if i % 2 else "garbage", "finish_reason": "stop", "error": None}
        for i, qid in enumerate(QUESTIONS)
    ]  # fmt: skip
    (run / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in raws) + "\n")
    df = pd.read_parquet(score_run(run, data))
    assert len(df) == len(raws) == 4  # nothing dropped
    assert {"correctness", "support", "answer", "qtype", "field", "gold_value"} <= set(df.columns)
    assert set(df.correctness) <= {c.value for c in C}


# --- robustness: no model output may crash parsing or scoring --------------------------------

WEIRD_ANSWERS = [
    True, False, 0, -1, 1e9, 1e-9, float("inf"), "", "  ", "abc", "yes", "N/A", "none", "UNKNOWN",
    "2-for-1", "2 for", "for 1", "divide by", "divide by x", "reduce by -3", "divide by 0",
    "2024-13-45", "June 31, 2024", "0000-00-00", "$", "$$$", "1,2,3", "1e999", "NaN", "é中",
    "x" * 5000, [1, 2], {"a": 1}, None,
]  # fmt: skip


@pytest.mark.parametrize("field", list(FieldName) + list(DerivedField))
def test_no_answer_value_can_crash_scoring(field):
    from optionverify.schemas import QType

    qtype = QType.DERIVED if isinstance(field, DerivedField) else QType.LOOKUP
    q = Question(question_id="Z-Q1", event_id="E901", qtype=qtype, field=field, text="?")
    for gold, answerable in ((75, True), ("UNKNOWN", False)):
        a = Answer(question_id="Z-Q1", gold_value=gold, answerable=answerable)
        for value in WEIRD_ANSWERS:
            for quote in (None, "", "Strike prices will be divided by 2.", "x" * 400):
                content = json.dumps({"answer": value, "source_id": "F0001", "quote": quote})
                row = {
                    "run_id": "r", "question_id": "Z-Q1", "event_id": "E901", "model": "m",
                    "think": False, "seed": 0, "condition": "correct", "content": content,
                    "finish_reason": "stop", "error": None,
                }  # fmt: skip
                out = score_row(row, q, a, [DOC1])
                assert out["correctness"] in {c.value for c in C}
                assert out["support"] in {s.value for s in S}


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "}",
        "{}",
        "[]",
        "null",
        "true",
        '{"answer"',
        '{"answer": }',
        "```",
        "```json\n```",
        "{{{{{{",
        "}}}}}}",
        '{"a": {"b": {"c": [1, 2, {"d": 3}]}}}',
        "\u0000\u0001",
        "😀" * 100,
        '{"answer": 1}' * 500,
        "{" * 5000 + "}" * 5000,
        '{"answer": "' + "\\" * 999 + '"}',
        '{"answer": 1, "source_id": 5, "quote": ["x"]}',
        '{"answer": 1, "source_id": {"x": 1}}',
    ],
)
def test_garbage_content_is_labeled_not_raised(content):
    from optionverify.parsing.parse_output import parse_output

    for field in list(FieldName) + list(DerivedField):
        parsed = parse_output(content, "stop", field)
        assert parsed.status in {"ok", "invalid_json"}
    q = QUESTIONS["E902-Q1"]
    out = score_row(
        {"run_id": "r", "question_id": "E902-Q1", "event_id": "E902", "model": "m", "think": False,
         "seed": 0, "condition": "correct", "content": content, "finish_reason": "stop",
         "error": None}, q, ANSWERS["E902-Q1"], [DOC2],
    )  # fmt: skip
    assert out["correctness"] in {c.value for c in C}


def test_strike_rule_answer_that_is_not_a_rule_is_scored_not_crashed():
    # Regression: found by the end-to-end rehearsal. "yes" for a strike-rule question used to
    # raise IndexError in the support check and abort the whole `ov score` run.
    from optionverify.textmatch import value_in_quote

    assert (
        value_in_quote(FieldName.STRIKE_DIVISOR_OR_REDUCTION, "yes", "Strike Divisor: 2") is False
    )
    assert value_in_quote(FieldName.STRIKE_DIVISOR_OR_REDUCTION, "2-for-1", "a 2-for-1 split")
    assert value_in_quote(FieldName.STRIKE_DIVISOR_OR_REDUCTION, "divide by 2", "Strike Divisor: 2")


# --- support for yes/no and derived answers (found by tests/test_pipeline_behavior.py) ----------


@pytest.mark.parametrize(
    "field, value, quote, expected",
    [
        # strike_changes: the quote must state a strike rule, and the answer must agree with it
        (FieldName.STRIKE_CHANGES, True, "Strike Divisor: 2", True),
        (FieldName.STRIKE_CHANGES, False, "Strike Divisor: 2", False),
        (FieldName.STRIKE_CHANGES, False, "Strike Divisor: 1", True),
        (FieldName.STRIKE_CHANGES, True, "Strike Divisor: 1", False),
        (FieldName.STRIKE_CHANGES, False, "Strike Prices: No change", True),
        (FieldName.STRIKE_CHANGES, False, "SHO OPTIONS WILL NOT BE ADJUSTED", True),
        (FieldName.STRIKE_CHANGES, True, "Strike prices will be reduced by 5.00.", True),
        (
            FieldName.STRIKE_CHANGES,
            False,
            "New Deliverable Per Contract: 100 shares",
            False,
        ),  # silent
        (FieldName.STRIKE_CHANGES, True, "The record date is June 1, 2024.", False),  # unrelated
        # cash_in_lieu
        (FieldName.CASH_IN_LIEU, True, "Cash will be paid in lieu of fractional GE shares.", True),
        (
            FieldName.CASH_IN_LIEU,
            False,
            "Cash will be paid in lieu of fractional GE shares.",
            False,
        ),
        (FieldName.CASH_IN_LIEU, False, "There is no cash in lieu of fractional shares.", True),
        (FieldName.CASH_IN_LIEU, True, "Strike Divisor: 2", False),
        # a bare yes/no with no known field has nothing to be checked against
        (None, True, "Strike Divisor: 2", False),
        # a number stated by implication: "will not be adjusted" means one contract per original
        (FieldName.CONTRACTS_PER_ORIGINAL, 1, "SHO OPTIONS WILL NOT BE ADJUSTED", True),
        (FieldName.CONTRACTS_PER_ORIGINAL, 2, "SHO OPTIONS WILL NOT BE ADJUSTED", False),
    ],
)
def test_boolean_and_implied_values_need_real_support(field, value, quote, expected):
    assert value_in_quote(field, value, quote) is expected


DERIVED_Q = (
    "A XYZ call had a $150 strike before the 2-for-1 stock split. What is the adjusted strike?"
)


def test_derived_support_needs_the_rule_and_a_result_that_follows_from_it():
    f = DerivedField.ADJUSTED_STRIKE
    rule = "Strike prices will be divided by 2."
    # right answer + the rule: supported
    assert is_supported(f, 75.0, "F0001", rule, [DOC1], question=DERIVED_Q)
    # wrong answer citing the real rule: not supported (it does not follow)
    assert not is_supported(f, 80.0, "F0001", rule, [DOC1], question=DERIVED_Q)
    # right answer citing a real but irrelevant line (the memo header): not supported
    header = "Information Memo #F0001"
    assert not is_supported(f, 75.0, "F0001", header, [DOC1], question=DERIVED_Q)
    # without the question only the rule statement can be checked
    assert is_supported(f, 80.0, "F0001", rule, [DOC1])
    assert not is_supported(f, 80.0, "F0001", header, [DOC1])


def test_derived_contracts_and_position_follow_the_cited_memo():
    import csv

    from conftest import REPO_ROOT

    memo_id = next(
        r["memo_id"] for r in csv.DictReader((REPO_ROOT / "data/events.csv").open())
        if r["event_id"] == "E005"
    )  # fmt: skip
    doc = ContextItem(
        source_id=memo_id,
        text=(REPO_ROOT / "data/text" / f"{memo_id}.txt").read_text(encoding="utf-8"),
    )  # 4-for-1: Contract Multiplier 4, deliverable 100
    n3 = "A trader held 3 BOFI contracts before the 4-for-1 stock split. "
    contracts_q = n3 + "How many contracts do they hold after the adjustment?"
    shares_q = n3 + "After the adjustment, how many shares in total do they deliver?"
    mult = "Contract Multiplier: 4"
    deliv = "New Deliverable"  # the memo line is "New Deliverable\nPer Contract: 100 ..."
    f = DerivedField
    assert is_supported(f.ADJUSTED_CONTRACTS, 12, memo_id, mult, [doc], question=contracts_q)
    assert not is_supported(f.ADJUSTED_CONTRACTS, 3, memo_id, mult, [doc], question=contracts_q)
    assert not is_supported(f.ADJUSTED_CONTRACTS, 12, memo_id, deliv, [doc], question=contracts_q)
    import re

    quote = re.search(r"New Deliverable\s+Per Contract: 100[^\n]*", doc.text).group(0)
    assert is_supported(f.POSITION_SHARES, 1200, memo_id, quote, [doc], question=shares_q)
    assert not is_supported(f.POSITION_SHARES, 300, memo_id, quote, [doc], question=shares_q)


def test_a_bare_value_is_too_short_to_count_as_a_supporting_quote():
    from optionverify.schemas import ContextItem, FieldName
    from optionverify.textmatch import MIN_QUOTE_CHARS, is_supported

    doc = [ContextItem(source_id="M1", text="Strike Divisor: 2\nNew Multiplier: 100\n")]
    assert not is_supported(FieldName.NEW_MULTIPLIER, 100, "M1", "100", doc)
    assert not is_supported(FieldName.NEW_MULTIPLIER, 100, "M1", "  100  ", doc)
    assert is_supported(FieldName.NEW_MULTIPLIER, 100, "M1", "New Multiplier: 100", doc)
    assert len("strike divisor: 2") >= MIN_QUOTE_CHARS


def test_silent_field_answers_are_normalized_as_numbers():
    from optionverify.parsing.parse_output import normalize_answer
    from optionverify.schemas import SilentField

    assert normalize_answer("$1,208.88", SilentField.CLOSING_PRICE) == 1208.88
    assert normalize_answer("unknown", SilentField.OPEN_INTEREST) == "UNKNOWN"
