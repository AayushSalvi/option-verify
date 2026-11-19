"""Phase 6: 120-200 questions, every qtype present, no answer value in questions.jsonl."""

import json
from collections import Counter

import pytest

from conftest import FIXTURES, REPO_ROOT, read_jsonl
from optionverify.questions.generate import (
    generate_questions,
    leaks,
    load_announced,
    load_gold,
    make_questions,
)
from optionverify.schemas import UNKNOWN, Answer, FieldName, QType, Question, SilentField

GOLD_DIR = REPO_ROOT / "data" / "gold"
EVENTS_CSV = REPO_ROOT / "data" / "events.csv"


@pytest.fixture(scope="module")
def real():
    return generate_questions(load_gold(GOLD_DIR), seed=0, announced=load_announced(EVENTS_CSV))


# --- leak detector ---------------------------------------------------------------------------


def test_leaks_numbers_match_whole_tokens_only():
    assert leaks("deliver 150 shares", 150)
    assert leaks("a $75.00 strike", 75)
    assert leaks("a $75 strike", 75.0)
    assert not leaks("a $1500 strike", 150)
    assert not leaks("a $150.5 strike", 150)
    assert not leaks("a $150 strike", 75)


def test_leaks_strings_and_ignored_values():
    assert leaks("the 2-for-1 split", "2-for-1")
    assert leaks("symbol xyz1 here", "XYZ1")
    assert not leaks("symbol XYZ12", "XYZ1")
    assert not leaks("did it change?", False)  # booleans and UNKNOWN can't leak
    assert not leaks("anything", UNKNOWN)


# --- real data -------------------------------------------------------------------------------


def test_question_count_and_qtypes(real):
    questions, answers = real
    assert 120 <= len(questions) <= 200
    assert len(questions) == len(answers)
    assert {q.qtype for q in questions} == set(QType)


def test_no_answer_value_appears_in_question_text(real):
    questions, answers = real
    for q, a in zip(questions, answers, strict=True):
        assert q.question_id == a.question_id
        assert not leaks(q.text, a.gold_value), (q.question_id, q.text, a.gold_value)


def test_each_event_gets_four_or_five_questions_on_distinct_fields(real):
    questions, _ = real
    by_event: dict[str, list[Question]] = {}
    for q in questions:
        by_event.setdefault(q.event_id, []).append(q)
    assert len(by_event) == 36
    for event_id, qs in by_event.items():
        assert 4 <= len(qs) <= 5, event_id
        assert len({q.field for q in qs}) == len(qs), event_id  # one question per field


def test_ids_unique_and_consistent(real):
    questions, answers = real
    ids = [q.question_id for q in questions]
    assert len(set(ids)) == len(ids)
    assert all(q.question_id.startswith(q.event_id + "-Q") for q in questions)
    assert {a.question_id for a in answers} == set(ids)


def test_answers_agree_with_gold(real):
    questions, answers = real
    golds = load_gold(GOLD_DIR)
    for q, a in zip(questions, answers, strict=True):
        if q.qtype == QType.DERIVED:
            assert a.answerable and a.derivation
            continue
        if q.qtype == QType.UNANSWERABLE:
            assert isinstance(q.field, SilentField)
            assert a.gold_value == UNKNOWN and not a.answerable
            continue
        fg = golds[q.event_id].fields[FieldName(q.field)]
        assert a.answerable and fg.answerable
        if q.qtype == QType.NEGATIVE:
            assert a.gold_value is False


def test_derived_answers_are_nonnegative_numbers_with_a_derivation(real):
    questions, answers = real
    derived = [(q, a) for q, a in zip(questions, answers, strict=True) if q.qtype == QType.DERIVED]
    assert len(derived) >= 25
    for q, a in derived:
        assert isinstance(a.gold_value, int | float) and a.gold_value > 0, q.question_id
        assert a.derivation


def test_ordinary_dividends_get_the_negative_control_and_no_derived_question(real):
    questions, _ = real
    golds = load_gold(GOLD_DIR)
    for q in questions:
        if golds[q.event_id].event_type == "dividend_ordinary":
            assert q.qtype != QType.DERIVED
    ordinary = {e for e, g in golds.items() if g.event_type == "dividend_ordinary"}
    negs = {q.event_id for q in questions if q.qtype == QType.NEGATIVE}
    assert ordinary <= negs


def test_generation_is_deterministic_and_seed_sensitive():
    golds = load_gold(GOLD_DIR)
    a1, _ = generate_questions(golds, seed=0)
    a2, _ = generate_questions(golds, seed=0)
    b, _ = generate_questions(golds, seed=1)
    assert [q.model_dump() for q in a1] == [q.model_dump() for q in a2]
    assert [q.text for q in a1] != [q.text for q in b]


def test_make_questions_writes_two_separate_files(tmp_path):
    q_path, a_path = make_questions(GOLD_DIR, tmp_path, seed=0)
    q_rows, a_rows = read_jsonl(q_path), read_jsonl(a_path)
    assert q_path != a_path and len(q_rows) == len(a_rows)
    for row in q_rows:
        Question.model_validate(row)
        assert "gold_value" not in row and "derivation" not in row
    for row in a_rows:
        Answer.model_validate(row)
    # Question rows must carry exactly the documented keys.
    assert set(q_rows[0]) == {"question_id", "event_id", "qtype", "field", "text"}


# --- fixtures --------------------------------------------------------------------------------


def test_fixture_events_generate_valid_questions(tmp_path):
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    for p in (FIXTURES / "gold").glob("E9*.json"):
        (gold_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    questions, answers = generate_questions(load_gold(gold_dir), seed=0)
    assert {q.event_id for q in questions} == {"E901", "E902"}
    derived = {
        q.event_id: a for q, a in zip(questions, answers, strict=True) if q.qtype == "derived"
    }
    assert set(derived) == {"E901", "E902"}
    # E901 is a 2-for-1: the derived answer is computed by code from the gold rule.
    assert json.loads(json.dumps(derived["E901"].gold_value)) > 0
    assert all(not leaks(q.text, a.gold_value) for q, a in zip(questions, answers, strict=True))
    assert Counter(q.field for q in questions)  # non-empty


# --- event dates and memo-silent unanswerables -------------------------------------------


def test_every_question_names_its_event_by_announcement_month(real):
    questions, _ = real
    announced = load_announced(EVENTS_CSV)
    for q in questions:
        assert f"announced in {announced[q.event_id]}" in q.text, q.question_id


def test_events_of_one_issuer_get_distinguishable_questions(real):
    questions, _ = real
    golds = load_gold(GOLD_DIR)
    cost = {g.event_id for g in golds.values() if g.ticker == "COST"}
    assert len(cost) == 4
    announced = load_announced(EVENTS_CSV)
    assert len({announced[e] for e in cost}) == 4  # four different months
    for q in questions:
        if q.event_id in cost:
            others = {announced[e] for e in cost if e != q.event_id}
            assert not any(f"announced in {m}" in q.text for m in others), q.question_id


def test_unanswerable_questions_ask_memo_silent_facts_balanced_over_events(real):
    questions, _ = real
    silent = [q for q in questions if q.qtype == QType.UNANSWERABLE]
    assert len(silent) == 36  # one per event
    assert {q.event_id for q in silent} == {q.event_id for q in questions}
    counts = Counter(q.field for q in silent)
    assert set(counts) == set(SilentField)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_memos_never_state_the_silent_facts():
    words = ["open interest", "shares outstanding", "closing price", "closed at"]
    for path in (REPO_ROOT / "data" / "text").glob("*.txt"):
        text = path.read_text(encoding="utf-8").lower()
        assert not any(w in text for w in words), path.name


def test_generation_without_dates_still_works_for_unit_fixtures():
    questions, _ = generate_questions(load_gold(GOLD_DIR), seed=0)
    assert all("announced in" not in q.text for q in questions)


def test_question_texts_are_unique_across_events(real):
    """Two events must never get word-for-word identical questions with different answers."""
    questions, _ = real
    texts = [q.text for q in questions]
    assert len(texts) == len(set(texts))


def test_question_wording_avoids_the_memos_contract_multiplier_term(real):
    """'Contract Multiplier' in a memo is the contract count; the multiplier question must not
    use that name (dev pilot: the model answered 3.00 for a 3-for-1 split)."""
    questions, _ = real
    assert not any("contract multiplier" in q.text.lower() for q in questions)


def test_ordinary_dividends_are_not_asked_an_effective_date(real):
    questions, _ = real
    golds = load_gold(GOLD_DIR)
    for q in questions:
        if golds[q.event_id].event_type == "dividend_ordinary":
            assert q.field != FieldName.EFFECTIVE_DATE, q.question_id
