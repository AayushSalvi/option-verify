"""Phase 1: fixture files load into the schemas, and bad records raise."""

import copy

import pytest
from pydantic import ValidationError

from conftest import FIXTURES, read_csv, read_json, read_jsonl
from optionverify.schemas import (
    UNKNOWN,
    Answer,
    CorrectnessLabel,
    CounterfactualVariant,
    DerivedField,
    DistractorMeta,
    Event,
    EventGold,
    EventType,
    FieldGold,
    FieldName,
    ModelOutput,
    QType,
    Question,
    ScoredAnswer,
    SupportLabel,
)

# --------------------------------------------------------------------------- fixtures load


def test_fixture_events_load():
    events = [Event.model_validate(r) for r in read_csv(FIXTURES / "events.csv")]
    assert [e.event_id for e in events] == ["E901", "E902"]
    assert events[0].event_type is EventType.SPLIT_STANDARD
    assert events[1].event_type is EventType.SPLIT_NONSTANDARD
    assert all(e.split is None for e in events)  # blank csv split -> None
    assert events[0].well_known is False


@pytest.mark.parametrize("event_id", ["E901", "E902"])
def test_fixture_gold_loads_and_evidence_matches_memo(event_id):
    gold = EventGold.model_validate(read_json(FIXTURES / "gold" / f"{event_id}.json"))
    assert set(gold.fields) == set(FieldName)
    text = (FIXTURES / "text" / f"{gold.memo_id}.txt").read_text(encoding="utf-8")
    for name, fg in gold.fields.items():
        if fg.answerable:
            start, end = fg.offsets
            assert text[start:end] == fg.evidence, name


def test_fixture_gold_values():
    g1 = EventGold.model_validate(read_json(FIXTURES / "gold" / "E901.json"))
    g2 = EventGold.model_validate(read_json(FIXTURES / "gold" / "E902.json"))
    assert g1.fields[FieldName.CONTRACTS_PER_ORIGINAL].value == 2
    assert g1.fields[FieldName.STRIKE_CHANGES].value is True
    assert g1.fields[FieldName.CASH_IN_LIEU].value == UNKNOWN
    assert g2.fields[FieldName.NEW_DELIVERABLE_SHARES].value == 150
    assert g2.fields[FieldName.STRIKE_CHANGES].value is False


def test_fixture_questions_and_answers_load_and_align():
    questions = [Question.model_validate(r) for r in read_jsonl(FIXTURES / "questions.jsonl")]
    answers = [Answer.model_validate(r) for r in read_jsonl(FIXTURES / "answers.jsonl")]
    assert {q.qtype for q in questions} == set(QType)
    assert [q.question_id for q in questions] == [a.question_id for a in answers]
    derived = next(q for q in questions if q.qtype is QType.DERIVED)
    assert derived.field is DerivedField.ADJUSTED_STRIKE
    by_id = {a.question_id: a for a in answers}
    assert by_id["E901-Q1"].gold_value == 75.0
    assert by_id["E901-Q2"].answerable is False
    assert by_id["E902-Q2"].gold_value is False


def test_label_values_match_evaluation_doc():
    assert {x.value for x in CorrectnessLabel} == {
        "correct",
        "hallucinated",
        "correct_abstain",
        "over_abstain",
        "invalid_json",
        "truncated",
    }
    assert SupportLabel("n/a") is SupportLabel.NA


# --------------------------------------------------------------------------- bad events

GOOD_EVENT = read_csv(FIXTURES / "events.csv")[0]


def _event_with(**changes):
    row = dict(GOOD_EVENT)
    for k, v in changes.items():
        if v is None:
            row.pop(k)
        else:
            row[k] = v
    return row


@pytest.mark.parametrize(
    "changes",
    [
        {"ticker": None},  # missing field
        {"event_type": "split"},  # wrong enum
        {"event_id": "7"},  # bad id format
        {"memo_date": "2024-13-01"},  # impossible date
        {"effective_date": "June 10, 2024"},  # not ISO
        {"well_known": "maybe"},
        {"split": "train"},
        {"extra_column": "x"},  # unknown key
    ],
)
def test_bad_event_raises(changes):
    with pytest.raises(ValidationError):
        Event.model_validate(_event_with(**changes))


def test_event_split_accepts_dev_and_test():
    assert Event.model_validate(_event_with(split="test")).split == "test"


# --------------------------------------------------------------------------- bad gold


@pytest.mark.parametrize(
    "field_gold",
    [
        {"value": 100, "answerable": False, "evidence": None, "offsets": None},
        {"value": UNKNOWN, "answerable": True, "evidence": "x", "offsets": [0, 1]},
        {"value": 100, "answerable": True, "evidence": None, "offsets": [0, 1]},
        {"value": 100, "answerable": True, "evidence": "x", "offsets": None},
        {"value": 100, "answerable": True, "evidence": "x", "offsets": [5, 5]},
        {"value": UNKNOWN, "answerable": False, "evidence": "x", "offsets": None},
        {"value": 100, "answerable": True, "evidence": "x", "offsets": [0, 1], "note": "?"},
    ],
)
def test_bad_field_gold_raises(field_gold):
    with pytest.raises(ValidationError):
        FieldGold.model_validate(field_gold)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("adjustment_ratio", "two for one"),
        ("adjustment_ratio", 2),
        ("new_deliverable_shares", "100"),  # string, not number
        ("new_deliverable_shares", True),  # bool is not a number here
        ("new_deliverable_shares", -100),
        ("strike_changes", "yes"),
        ("strike_divisor_or_reduction", "halve it"),
        ("effective_date", "June 10, 2024"),
        ("effective_date", "2024-6-10"),
        ("new_option_symbol", " "),
    ],
)
def test_gold_wrong_value_type_raises(gold_e901, field, bad_value):
    gold_e901["fields"][field]["value"] = bad_value
    with pytest.raises(ValidationError, match=field):
        EventGold.model_validate(gold_e901)


def test_gold_missing_field_raises(gold_e901):
    del gold_e901["fields"]["new_multiplier"]
    with pytest.raises(ValidationError, match="missing fields"):
        EventGold.model_validate(gold_e901)


def test_gold_unknown_field_name_raises(gold_e901):
    gold_e901["fields"]["new_strike"] = copy.deepcopy(gold_e901["fields"]["new_multiplier"])
    with pytest.raises(ValidationError):
        EventGold.model_validate(gold_e901)


def test_gold_wrong_event_type_raises(gold_e901):
    gold_e901["event_type"] = "stock_split"
    with pytest.raises(ValidationError):
        EventGold.model_validate(gold_e901)


def test_gold_accepts_other_valid_formats(gold_e901):
    f = gold_e901["fields"]
    f["adjustment_ratio"]["value"] = "1-for-10"
    f["strike_divisor_or_reduction"]["value"] = "reduce by 1.50"
    f["new_deliverable_shares"]["value"] = 10
    EventGold.model_validate(gold_e901)


# --------------------------------------------------------------------------- bad questions


QUESTION = {
    "question_id": "Q1",
    "event_id": "E901",
    "qtype": "lookup",
    "field": "new_multiplier",
    "text": "What is the multiplier?",
}


@pytest.mark.parametrize(
    "changes",
    [
        {"qtype": "trivia"},
        {"field": "new_strike"},
        {"qtype": "derived"},  # derived must target a calc quantity
        {"field": "adjusted_strike"},  # a lookup cannot target a calc quantity
        {"text": ""},
        {"event_id": "E1"},
    ],
)
def test_bad_question_raises(changes):
    with pytest.raises(ValidationError):
        Question.model_validate({**QUESTION, **changes})


@pytest.mark.parametrize(
    "answer",
    [
        {"question_id": "Q1", "gold_value": 100, "answerable": False},
        {"question_id": "Q1", "gold_value": UNKNOWN, "answerable": True},
        {"question_id": "Q1", "answerable": True},  # missing gold_value
    ],
)
def test_bad_answer_raises(answer):
    with pytest.raises(ValidationError):
        Answer.model_validate(answer)


# --------------------------------------------------------------------------- other records


VARIANT = {
    "variant_id": "E901-ratio-small",
    "event_id": "E901",
    "source_memo_id": "F0001",
    "field": "adjustment_ratio",
    "original_value": "2-for-1",
    "new_value": "3-for-1",
    "magnitude": "small",
    "authentic": False,
}


def test_counterfactual_variant_loads():
    assert CounterfactualVariant.model_validate(VARIANT).authentic is False


@pytest.mark.parametrize(
    "changes",
    [
        {"authentic": True},  # must be marked non-authentic
        {"field": "new_multiplier"},  # not a field E2 perturbs
        {"new_value": "2-for-1"},  # no actual edit
        {"new_value": "three-for-one"},
        {"magnitude": "medium"},
    ],
)
def test_bad_counterfactual_variant_raises(changes):
    with pytest.raises(ValidationError):
        CounterfactualVariant.model_validate({**VARIANT, **changes})


def test_counterfactual_variant_requires_authentic_key():
    row = {k: v for k, v in VARIANT.items() if k != "authentic"}
    with pytest.raises(ValidationError):
        CounterfactualVariant.model_validate(row)


def test_model_output_ignores_extra_keys_but_needs_answer():
    out = ModelOutput.model_validate({"answer": 150, "source_id": "F0002", "quote": "q", "x": 1})
    assert out.answer == 150
    with pytest.raises(ValidationError):
        ModelOutput.model_validate({"source_id": "F0002"})


def test_distractor_meta():
    row = {
        "memo_id": "55555",
        "ticker": "XYZ",
        "event_type": "merger",
        "memo_date": "2024-05-21",
        "distractor_kind": "same_issuer",
        "for_event_id": "E901",
    }
    DistractorMeta.model_validate(row)
    with pytest.raises(ValidationError):
        DistractorMeta.model_validate({**row, "distractor_kind": "random"})
    with pytest.raises(ValidationError):
        DistractorMeta.model_validate({k: v for k, v in row.items() if k != "for_event_id"})


def test_scored_answer():
    row = {
        "run_id": "r1",
        "question_id": "E901-Q1",
        "event_id": "E901",
        "model": "qwen3-8b",
        "think": False,
        "seed": 0,
        "condition": "correct",
        "answer": None,
        "correctness": "invalid_json",
        "support": "n/a",
    }
    assert ScoredAnswer.model_validate(row).correctness is CorrectnessLabel.INVALID_JSON
    with pytest.raises(ValidationError):
        ScoredAnswer.model_validate({**row, "correctness": "wrong"})


def test_silent_fields_only_back_unanswerable_questions():
    from optionverify.schemas import SilentField

    q = Question(
        question_id="E001-Q2", event_id="E001", qtype="unanswerable",
        field="open_interest", text="How many open contracts?",
    )  # fmt: skip
    assert q.field is SilentField.OPEN_INTEREST
    with pytest.raises(ValidationError, match="never stated"):
        Question(
            question_id="E001-Q2", event_id="E001", qtype="lookup",
            field="closing_price", text="What was the close?",
        )  # fmt: skip
