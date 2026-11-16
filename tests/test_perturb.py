"""Phase 13: counterfactual edits are consistent: no old value survives, dependent terms follow."""

import random
from datetime import date

import pytest

from conftest import REPO_ROOT, read_jsonl
from optionverify.counterfactual.perturb import (
    PerturbError,
    date_tokens,
    edit_date,
    edit_deliverable,
    edit_ratio,
    eligible_fields,
    load_events,
    make_counterfactuals,
    make_variant,
    perturbed_value,
    select_events,
)
from optionverify.schemas import (
    CounterfactualVariant,
    EventGold,
    EventType,
    FieldName,
    Magnitude,
    Question,
)
from optionverify.verify.typed_verifier import extract_fields

DATA = REPO_ROOT / "data"
F = FieldName

SPLIT_MEMO = """\
#99999
Subject: Acme, Inc. - 2 For 1 Stock Split
Acme, Inc. (ACME) has announced a 2 for 1 stock split. The Ex-distribution Date is June 10,
2024. The Payable Date is June 7, 2024. The Record Date is 5/31/24.
Contract Adjustment
Effective Date: June 10, 2024
New Multiplier: 100 (e.g., for premium or strike dollar extensions 1.00 will equal $100)
Contract Multiplier: 2.00
Strike Divisor: 2.00
New Deliverable
Per Contract: 100 Acme, Inc. (ACME) Common Shares
Old Strike New Strike
5.00 2.50
15.00 7.50
25.00 12.50
Strike prices are rounded.
"""


# --- new values (the spec's table) -------------------------------------------------------------


def pv(field, original, magnitude, seed=0):
    return perturbed_value(field, original, magnitude, random.Random(seed))


def test_ratio_values_follow_the_spec_table():
    assert pv(F.ADJUSTMENT_RATIO, "2-for-1", Magnitude.SMALL) == "3-for-1"
    assert pv(F.ADJUSTMENT_RATIO, "2-for-1", Magnitude.LARGE) == "10-for-1"
    assert pv(F.ADJUSTMENT_RATIO, "20-for-1", Magnitude.LARGE) == "100-for-1"
    with pytest.raises(PerturbError):
        pv(F.ADJUSTMENT_RATIO, "3-for-2", Magnitude.SMALL)  # not N-for-1


def test_deliverable_values_follow_the_spec_table():
    assert pv(F.NEW_DELIVERABLE_SHARES, 150, Magnitude.SMALL) == 160
    assert pv(F.NEW_DELIVERABLE_SHARES, 150, Magnitude.LARGE) == 1000


def test_date_values_are_one_business_day_or_one_year():
    for seed in range(20):
        small = date.fromisoformat(pv(F.EFFECTIVE_DATE, "2024-06-14", Magnitude.SMALL, seed))
        assert small in (date(2024, 6, 13), date(2024, 6, 17))  # Friday -> Mon, never a weekend
        assert small.weekday() < 5
        assert pv(F.EFFECTIVE_DATE, "2024-06-14", Magnitude.LARGE, seed) in (
            "2023-06-14",
            "2025-06-14",
        )
    assert pv(F.EFFECTIVE_DATE, "2024-02-29", Magnitude.LARGE, 1) in ("2023-02-28", "2025-02-28")


# --- ratio edit ------------------------------------------------------------------------------


def test_ratio_edit_updates_every_dependent_term():
    out = edit_ratio(SPLIT_MEMO, 2, 10)
    assert "10 For 1 Stock Split" in out and "announced a 10 for 1 stock split" in out
    assert "Contract Multiplier: 10.00" in out and "Strike Divisor: 10.00" in out
    assert "5.00 0.50" in out and "15.00 1.50" in out and "25.00 2.50" in out  # table recomputed
    assert "2 For 1" not in out and "2 for 1" not in out and "Divisor: 2.00" not in out
    ex = extract_fields(out)
    assert ex.get(F.ADJUSTMENT_RATIO) == "10-for-1"
    assert ex.get(F.STRIKE_DIVISOR_OR_REDUCTION) == "divide by 10"
    assert ex.get(F.CONTRACTS_PER_ORIGINAL) == 10
    assert ex.get(F.EFFECTIVE_DATE) == "2024-06-10"  # fields not being edited are untouched


def test_ratio_edit_leaves_other_numbers_alone():
    out = edit_ratio(SPLIT_MEMO, 2, 3)
    assert "Per Contract: 100 Acme" in out and "New Multiplier: 100" in out
    assert "12 For" not in out and "#99999" in out


def test_ratio_edit_refuses_an_inconsistent_original():
    broken = SPLIT_MEMO.replace("Strike Divisor: 2.00", "Strike Divisor: 4.00")
    with pytest.raises(PerturbError, match="Strike Divisor"):
        edit_ratio(broken, 2, 3)
    with pytest.raises(PerturbError, match="Contract Multiplier"):
        edit_ratio("Acme announced a 2 for 1 split.", 2, 3)


# --- deliverable edit ------------------------------------------------------------------------


def test_deliverable_edit_updates_multiplier_and_dollar_examples():
    memo = (
        "New Multiplier: 150 (e.g., a premium of 1.50 equals $225.00;\n"
        "a strike of 143.00 yields $21,450.00).\n"
        "New Deliverable\nPer Contract: 150 Rollins, Inc. (ROL) Common Shares\n"
    )
    out = edit_deliverable(memo, 150, 160)
    assert "New Multiplier: 160" in out and "Per Contract: 160 Rollins" in out
    assert "1.50 equals $240.00" in out and "143.00 yields $22,880.00" in out
    assert "150" not in out
    ex = extract_fields(out)
    assert ex.get(F.NEW_DELIVERABLE_SHARES) == 160 and ex.get(F.NEW_MULTIPLIER) == 160


def test_deliverable_edit_keeps_a_multiplier_that_was_not_the_deliverable():
    out = edit_deliverable(SPLIT_MEMO.replace("100 Acme", "5 Acme"), 5, 15)
    assert "New Multiplier: 100" in out and "Per Contract: 15 Acme" in out


def test_deliverable_edit_needs_the_line_and_the_right_original():
    with pytest.raises(PerturbError):
        edit_deliverable("no such line", 100, 110)
    with pytest.raises(PerturbError):
        edit_deliverable(SPLIT_MEMO, 150, 160)


# --- date edit -------------------------------------------------------------------------------


def test_date_edit_moves_all_formats_and_nearby_dates_together():
    old, new = date(2024, 6, 10), date(2024, 6, 11)
    out = edit_date(SPLIT_MEMO, old, new)
    assert "Effective Date: June 11, 2024" in out and "is June 11,\n2024" in out  # line break kept
    assert "Payable Date is June 8, 2024" in out  # moved by the same one day
    assert "Record Date is 6/1/24" in out  # numeric two-digit-year format kept ("5/31/24" +1)
    assert date_tokens(out).count(new) == 2
    assert extract_fields(out).get(F.EFFECTIVE_DATE) == "2024-06-11"


def test_date_edit_keeps_case_padding_and_leaves_far_dates():
    memo = (
        "DATE: MARCH 24, 2015\nEX-DATE: 04/09/2015\nEffective Date: April 9, 2015\n"
        "By-Law of May 3, 2001\n"
    )
    out = edit_date(memo, date(2015, 4, 9), date(2016, 4, 9))
    assert "DATE: MARCH 24, 2016" in out  # uppercase kept, nearby date moved a year with it
    assert "EX-DATE: 04/09/2016" in out  # zero padding kept
    assert "Effective Date: April 9, 2016" in out
    assert "May 3, 2001" in out  # 14 years away: untouched


# --- variants --------------------------------------------------------------------------------


def event_and_gold(event_id):
    event = next(e for e in load_events(DATA / "events.csv") if e.event_id == event_id)
    gold = EventGold.model_validate_json((DATA / "gold" / f"{event_id}.json").read_text())
    return event, gold, (DATA / "text" / f"{event.memo_id}.txt").read_text()


def test_make_variant_returns_a_consistent_edit_with_question_and_answer():
    event, gold, text = event_and_gold("E028")  # AMZN 20-for-1
    v = make_variant(event, gold, text, F.ADJUSTMENT_RATIO, Magnitude.SMALL)
    assert v.meta.variant_id == "E028-ratio-small" and v.meta.authentic is False
    assert (v.meta.original_value, v.meta.new_value) == ("20-for-1", "21-for-1")
    assert v.answer.gold_value == "21-for-1" and v.question.question_id == "E028-ratio-small-Q1"
    assert "20-for-1" not in v.question.text and "21-for-1" not in v.question.text
    assert "20 for 1" not in v.text.lower() and "authentic" not in v.text.lower()
    assert extract_fields(v.text).get(F.CONTRACTS_PER_ORIGINAL) == 21


def test_ineligible_edits_are_refused():
    event, gold, text = event_and_gold("E017")  # reverse split
    with pytest.raises(PerturbError, match="not perturbed"):
        make_variant(event, gold, text, F.ADJUSTMENT_RATIO, Magnitude.SMALL)
    with pytest.raises(PerturbError, match="not perturbed"):
        make_variant(event, gold, text, F.NEW_DELIVERABLE_SHARES, Magnitude.LARGE)
    event, gold, text = event_and_gold("E007")  # ordinary dividend: no ratio, only a date
    assert eligible_fields(event.event_type) == [F.EFFECTIVE_DATE]


# --- the generated set -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("cf")
    result = make_counterfactuals(DATA, out_dir=out, n_events=15, seed=0)
    return out, result


def test_generation_is_deterministic(generated, tmp_path):
    out, _ = generated
    again = make_counterfactuals(DATA, out_dir=tmp_path, n_events=15, seed=0)
    assert again["variants"] > 0
    for name in ("index.jsonl", "questions.jsonl", "answers.jsonl"):
        assert (out / name).read_text() == (tmp_path / name).read_text()


def test_selection_is_balanced_and_has_at_most_one_costco():
    events = load_events(DATA / "events.csv")
    chosen = select_events(events, 15, seed=0)
    assert len(chosen) == 15
    assert sum(e.well_known for e in chosen) == 8 and sum(not e.well_known for e in chosen) == 7
    assert sum(e.ticker == "COST" for e in chosen) <= 1


def test_every_variant_is_consistent_separate_and_marked_inauthentic(generated):
    out, result = generated
    assert result["rejected"] == [] and result["variants"] >= 70
    index = [CounterfactualVariant.model_validate(r) for r in read_jsonl(out / "index.jsonl")]
    events = {e.event_id: e for e in load_events(DATA / "events.csv")}
    for meta in index:
        assert meta.authentic is False
        edited = (out / meta.event_id / f"{meta.variant_id}.txt").read_text()
        original = (DATA / "text" / f"{events[meta.event_id].memo_id}.txt").read_text()
        assert edited != original
        ex, ex0 = extract_fields(edited), extract_fields(original)
        assert ex.get(meta.field) == meta.new_value
        for other in (F.ADJUSTMENT_RATIO, F.NEW_DELIVERABLE_SHARES, F.EFFECTIVE_DATE):
            if other != meta.field:  # fields that are not being edited stay exactly as they were
                assert ex.get(other) == ex0.get(other), (meta.variant_id, other)
        assert not any(w in edited.lower() for w in ("counterfactual", "altered", "authentic"))
    assert not str(out).startswith(str(DATA / "text"))  # never mixed with authentic memos


def test_questions_and_answers_line_up_and_do_not_leak(generated):
    out, _ = generated
    index = {r["variant_id"]: r for r in read_jsonl(out / "index.jsonl")}
    questions = [Question.model_validate(r) for r in read_jsonl(out / "questions.jsonl")]
    answers = {r["question_id"]: r for r in read_jsonl(out / "answers.jsonl")}
    assert len(questions) == len(index) == len(answers)
    for q in questions:
        variant = index[q.question_id.removesuffix("-Q1")]
        assert answers[q.question_id]["gold_value"] == variant["new_value"]
        assert str(variant["new_value"]) not in q.text
        assert str(variant["original_value"]) not in q.text


def test_large_edits_move_further_than_small_ones(generated):
    out, _ = generated
    rows = read_jsonl(out / "index.jsonl")
    by = {(r["event_id"], r["field"], r["magnitude"]): r for r in rows}
    for (event, field, magnitude), r in by.items():
        if magnitude != "small" or field == "effective_date":
            continue
        large = by[(event, field, "large")]
        orig = r["original_value"]
        n = lambda v: int(str(v).split("-")[0])  # noqa: E731
        assert abs(n(large["new_value"]) - n(orig)) > abs(n(r["new_value"]) - n(orig))


def test_event_type_eligibility(generated):
    out, _ = generated
    types = {e.event_id: e.event_type for e in load_events(DATA / "events.csv")}
    for r in read_jsonl(out / "index.jsonl"):
        if r["field"] == "adjustment_ratio":
            assert types[r["event_id"]] == EventType.SPLIT_STANDARD
        if r["field"] == "new_deliverable_shares":
            assert types[r["event_id"]] in (EventType.SPLIT_STANDARD, EventType.SPLIT_NONSTANDARD)
