"""Phase 14: V2 typed verifier. Gold is read here, in the test, only to check the extractor;
the verifier itself never sees it."""

import json

import pytest

from conftest import FIXTURES, REPO_ROOT, read_jsonl
from optionverify.schemas import UNKNOWN, ContextItem, DerivedField, EventGold, FieldName
from optionverify.verify.typed_verifier import extract_fields, infer_field, typed_check

F = FieldName
DATA = REPO_ROOT / "data"


def memo_for(event_id: str) -> tuple[EventGold, str]:
    gold = EventGold.model_validate_json((DATA / "gold" / f"{event_id}.json").read_text())
    return gold, (DATA / "text" / f"{gold.memo_id}.txt").read_text(encoding="utf-8")


def ctx(event_id: str) -> list[ContextItem]:
    gold, text = memo_for(event_id)
    return [ContextItem(source_id=gold.memo_id, text=text)]


# --- extraction ------------------------------------------------------------------------------


def test_extraction_never_returns_a_wrong_value_on_any_real_memo():
    from optionverify.schemas import canonical_field_value

    wrong, missing, spurious = [], [], []
    for path in sorted((DATA / "gold").glob("E[0-9][0-9][0-9].json")):
        gold, text = memo_for(path.stem)
        ex = extract_fields(text)
        for name, fg in gold.fields.items():
            got = ex.get(name)
            if not fg.answerable:
                if got is not None:
                    spurious.append((gold.event_id, name.value, got))
            elif got is None:
                missing.append((gold.event_id, name.value))
            elif got != canonical_field_value(name, fg.value):
                wrong.append((gold.event_id, name.value, got, fg.value))
    assert wrong == [] and spurious == []
    # The one multi-part deliverable ("1) 12 shares 2) cash in lieu") is withheld, not guessed.
    assert missing == [("E023", "new_deliverable_shares")]


def test_fixture_memos():
    ex = extract_fields((FIXTURES / "text" / "F0001.txt").read_text())
    assert ex.get(F.ADJUSTMENT_RATIO) == "2-for-1"
    assert ex.get(F.EFFECTIVE_DATE) == "2024-06-10"
    assert ex.get(F.NEW_DELIVERABLE_SHARES) == 100


def test_conflicting_statements_are_not_trusted():
    text = "Strike Divisor: 2\nStrike prices will be divided by 3.\nEffective Date: June 1, 2024"
    ex = extract_fields(text)
    assert F.STRIKE_DIVISOR_OR_REDUCTION in ex.conflicts
    assert ex.get(F.STRIKE_DIVISOR_OR_REDUCTION) is None
    assert ex.get(F.EFFECTIVE_DATE) == "2024-06-01"


def test_multipart_deliverable_is_a_conflict():
    ex = extract_fields("New Deliverable\nPer Contract: 1) 12 (New) GE Shares\n2) Cash in lieu")
    assert F.NEW_DELIVERABLE_SHARES in ex.conflicts


def test_empty_text_extracts_nothing():
    ex = extract_fields("An unrelated memo about a merger.")
    assert ex.values == {} and ex.conflicts == set()


# --- question -> field -----------------------------------------------------------------------


def test_infer_field_recovers_the_field_of_every_generated_question():
    rows = read_jsonl(DATA / "questions" / "questions.jsonl")
    bad = [r for r in rows if getattr(infer_field(r["text"]), "value", None) != r["field"]]
    assert bad == []


# --- decisions -------------------------------------------------------------------------------

Q_SHARES = "After the adjustment for the XYZ stock split, how many shares does one XYZ option contract deliver?"  # noqa: E501


def test_matching_answer_is_kept_and_contradiction_withheld():
    gold, _ = memo_for("E002")  # 3-for-2, 150 shares, divide by 1.5
    sid, c = gold.memo_id, ctx("E002")
    assert typed_check(150, sid, c, question=Q_SHARES).keep
    d = typed_check(100, sid, c, question=Q_SHARES)
    assert not d.keep and "contradicts" in d.reason and d.score == 0.0
    assert typed_check(150.0, sid, c, question=Q_SHARES).score == 1.0


def test_unknown_passes_and_missing_citations_are_withheld():
    gold, _ = memo_for("E002")
    c = ctx("E002")
    assert typed_check(UNKNOWN, None, c, question=Q_SHARES).keep
    assert not typed_check(150, None, c, question=Q_SHARES).keep
    assert not typed_check(150, "99999", c, question=Q_SHARES).keep
    assert not typed_check(150, gold.memo_id, c, question="Tell me a joke").keep


def test_unextractable_or_ambiguous_fields_are_withheld_even_when_the_answer_is_right():
    gold, _ = memo_for("E023")  # multi-part deliverable
    d = typed_check(12, gold.memo_id, ctx("E023"), question=Q_SHARES)
    assert not d.keep and "two ways" in d.reason
    g7, _ = memo_for("E007")  # ordinary dividend: memo states no multiplier
    q = "What is the contract multiplier for SHO options after the SHO regular cash dividend?"
    d = typed_check(100, g7.memo_id, ctx("E007"), question=q)
    assert not d.keep and "not extractable" in d.reason


def test_field_arg_overrides_the_question_text():
    gold, _ = memo_for("E002")
    assert typed_check(150, gold.memo_id, ctx("E002"), question="?", field_=F.NEW_MULTIPLIER).keep


@pytest.mark.parametrize(
    "answer, keep",
    [(50.0, True), (50.001, True), (51.0, False), (100.0, False), (UNKNOWN, True)],
)
def test_derived_strike_is_recomputed_with_the_calculator(answer, keep):
    gold, _ = memo_for("E005")  # 4-for-1, divide by 4
    q = "A BOFI call had a $200 strike before the 4-for-1 stock split. What is the adjusted strike?"
    assert typed_check(answer, gold.memo_id, ctx("E005"), question=q).keep is keep


def test_derived_contracts_and_position_shares():
    gold, _ = memo_for("E005")
    sid, c = gold.memo_id, ctx("E005")
    q1 = "A trader held 3 BOFI contracts before the 4-for-1 stock split. How many contracts do they hold after the adjustment?"  # noqa: E501
    assert typed_check(12, sid, c, question=q1).keep
    assert not typed_check(3, sid, c, question=q1).keep
    q2 = "A trader held 3 BOFI contracts before the 4-for-1 stock split. After the adjustment, how many shares in total do they deliver?"  # noqa: E501
    assert typed_check(1200, sid, c, question=q2).keep
    assert not typed_check(300, sid, c, question=q2).keep


def test_derived_question_missing_its_inputs_is_withheld():
    gold, _ = memo_for("E005")
    q = "What is the adjusted strike?"  # no strike in the question
    d = typed_check(50.0, gold.memo_id, ctx("E005"), question=q)
    assert not d.keep and "extraction failed" in d.reason


def test_special_dividend_strike_reduction():
    gold, _ = memo_for("E001")  # reduce by 5
    q = "A COST call had a $100 strike before the COST special cash dividend. What is the adjusted strike?"  # noqa: E501
    assert typed_check(95.0, gold.memo_id, ctx("E001"), question=q).keep
    assert not typed_check(100.0, gold.memo_id, ctx("E001"), question=q).keep


def test_verifier_only_decides_keep_or_withhold():
    d = typed_check(100, "x", [], question=Q_SHARES)
    assert set(vars(d)) == {"keep", "reason", "score"}  # no replacement value to substitute
    assert json.dumps(DerivedField.ADJUSTED_STRIKE.value)


# --- robustness: arbitrary model output and arbitrary documents must never crash a verifier ----

WEIRD = [
    True, False, 0, -1, 1e9, float("inf"), "", "  ", "abc", "yes", "none", "UNKNOWN", "2-for-1",
    "divide by", "reduce by -3", "2024-13-45", "June 31, 2024", "$", "x" * 3000, "é中",
]  # fmt: skip
GARBAGE_DOCS = [
    "", " ", "\n" * 50, "\x00\x01\x02", "Effective Date: not a date", "Effective Date: 99/99/99",
    "Strike Divisor: 0", "Strike Divisor: 1e9999", "Contract Multiplier: -3",
    "New Deliverable Per Contract: 1) 5 2) 6", "Strike prices will be divided by 0.",
    "1 for 0 split", "0 for 0 stock split", "Option Symbol: changes to", "A" * 4000,
]  # fmt: skip


@pytest.mark.parametrize("field", list(F) + list(DerivedField))
def test_typed_check_never_raises_on_odd_answers_or_documents(field):
    questions = [
        "?",
        "A XYZ call had a $150 strike before the 2-for-1 stock split. What is the adjusted strike?",
        "A trader held 3 XYZ contracts before the split. After the adjustment, how many shares?",
    ]
    for doc in GARBAGE_DOCS:
        context = [ContextItem(source_id="D", text=doc)]
        for answer in WEIRD:
            for q in questions:
                d = typed_check(answer, "D", context, question=q, field_=field)
                assert isinstance(d.keep, bool)


def test_quote_check_never_raises_on_odd_inputs():
    from optionverify.verify.quote_check import quote_check

    for doc in GARBAGE_DOCS:
        context = [ContextItem(source_id="D", text=doc)]
        for answer in WEIRD:
            for quote in (None, "", "q", doc[:50], "x" * 300):
                for field in [None, *F, *DerivedField]:
                    d = quote_check(answer, "D", quote, context, field=field)
                    assert isinstance(d.keep, bool)


def test_extractor_never_raises_on_garbage_documents():
    for doc in GARBAGE_DOCS:
        ex = extract_fields(doc)
        assert isinstance(ex.values, dict)


def test_infer_field_handles_empty_and_odd_questions():
    for q in ["", " ", "?" * 1000, "中文", "strike" * 500]:
        assert infer_field(q) is None or infer_field(q) in set(F) | set(DerivedField)
