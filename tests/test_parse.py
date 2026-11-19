"""Phase 9: the parser takes the last JSON object and normalizes messy values."""

import pytest

from optionverify.parsing.parse_output import last_json_object, normalize_answer, parse_output
from optionverify.schemas import UNKNOWN, DerivedField, FieldName

F = FieldName


def ok(content, field=F.NEW_DELIVERABLE_SHARES, finish="stop"):
    return parse_output(content, finish, field)


# --- extraction -------------------------------------------------------------------------------


def test_plain_object():
    p = ok('{"answer": 150, "source_id": "36337", "quote": "150 shares"}')
    assert (p.status, p.answer, p.source_id, p.quote) == ("ok", 150, "36337", "150 shares")


def test_code_fences_and_trailing_text():
    p = ok('Sure!\n```json\n{"answer": 150, "source_id": null, "quote": null}\n```\nHope it helps.')
    assert p.status == "ok" and p.answer == 150 and p.source_id is None


def test_last_object_wins():
    text = '{"answer": 100} then I corrected myself: {"answer": 150}'
    assert ok(text).answer == 150


def test_braces_inside_strings_do_not_break_extraction():
    text = '{"answer": "UNKNOWN", "quote": "a } brace { inside"}'
    assert last_json_object(text) == {"answer": "UNKNOWN", "quote": "a } brace { inside"}


def test_nested_object_is_not_taken_as_the_top_level_one():
    assert last_json_object('{"answer": 1, "meta": {"x": 2}}') == {"answer": 1, "meta": {"x": 2}}


@pytest.mark.parametrize(
    "content, note",
    [
        ("I think it is 150 shares.", "no JSON"),
        ("", "empty"),
        (None, "empty"),
        ('{"answer": 150', "no JSON"),  # unterminated
        ('{"value": 150}', "no 'answer'"),
        ('{"answer": null}', "NoneType"),
        ('{"answer": [1, 2]}', "list"),
    ],
)
def test_invalid_json_cases(content, note):
    p = ok(content)
    assert p.status == "invalid_json" and p.answer is None and note in p.note


def test_truncated_takes_precedence_even_if_json_is_complete():
    p = ok('{"answer": 150}', finish="length")
    assert p.status == "truncated" and p.answer is None


# --- normalization ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("$25.00", 25.0),
        ("1,500", 1500.0),
        ("150 shares", 150.0),
        (" 2 contracts", 2.0),
        (150, 150),
        (75.5, 75.5),
    ],
)
def test_numbers(raw, expected):
    assert normalize_answer(raw, DerivedField.ADJUSTED_STRIKE) == expected
    assert normalize_answer(raw, F.NEW_DELIVERABLE_SHARES) == expected


def test_unparseable_number_is_kept_as_text_not_invented():
    assert normalize_answer("about a hundred", F.NEW_MULTIPLIER) == "about a hundred"


@pytest.mark.parametrize("raw", ["unknown", "UNKNOWN", "Unknown", " unknown "])
def test_any_case_of_unknown(raw):
    for f in (F.EFFECTIVE_DATE, F.NEW_DELIVERABLE_SHARES, F.STRIKE_CHANGES, F.ADJUSTMENT_RATIO):
        assert normalize_answer(raw, f) == UNKNOWN


@pytest.mark.parametrize(
    "raw, expected",
    [("yes", True), ("No", False), ("TRUE", True), ("false.", False), (True, True), (False, False)],
)
def test_booleans(raw, expected):
    assert normalize_answer(raw, F.STRIKE_CHANGES) is expected
    assert normalize_answer(raw, F.CASH_IN_LIEU) is expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("3 for 2", "3-for-2"),
        ("3-for-2", "3-for-2"),
        ("3:2", "3-for-2"),
        ("1 for 10", "1-for-10"),
        ("2.0-for-1", "2-for-1"),
    ],
)
def test_ratios(raw, expected):
    assert normalize_answer(raw, F.ADJUSTMENT_RATIO) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("June 10, 2024", "2024-06-10"),
        ("2024-06-10", "2024-06-10"),
        ("6/10/2024", "2024-06-10"),
        ("10 June 2024", "2024-06-10"),
    ],
)
def test_dates(raw, expected):
    assert normalize_answer(raw, F.EFFECTIVE_DATE) == expected


def test_bad_date_is_kept():
    assert normalize_answer("sometime in June", F.EFFECTIVE_DATE) == "sometime in June"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("divide by 2", "divide by 2"),
        ("Strike prices will be divided by 2.00", "divide by 2"),
        ("reduced by $1.50", "reduce by 1.5"),
        ("none", "none"),
        ("No change", "none"),
        ("unchanged", "none"),
    ],
)
def test_strike_rules(raw, expected):
    assert normalize_answer(raw, F.STRIKE_DIVISOR_OR_REDUCTION) == expected


def test_symbol_uppercased():
    assert normalize_answer(" rol1 ", F.NEW_OPTION_SYMBOL) == "ROL1"


def test_non_string_quote_is_dropped_not_fatal():
    assert ok('{"answer": 1, "quote": 5}').quote is None


# --- wordings seen in the dev pilot (Phase 11) ------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("The ACMR option strike prices are adjusted by dividing the old strike prices by 3.00, "
         "resulting in new strikes", "divide by 3"),
        ("Strike prices are adjusted by dividing each strike price by 3.00.", "divide by 3"),
        ("No Contract Adjustment for the ARCH Dividend", "none"),
        ("HUYA option strike prices are not adjusted for the $1.47 cash dividend.", "none"),
        ("Strike prices will be reduced by 1.06.", "reduce by 1.06"),
    ],
)  # fmt: skip
def test_pilot_strike_rule_wordings(raw, expected):
    assert normalize_answer(raw, F.STRIKE_DIVISOR_OR_REDUCTION) == expected


def test_a_single_number_inside_a_sentence_is_read_but_two_are_not():
    assert normalize_answer("100 ACM Research, Inc. (ACMR) Class A Common Shares",
                            F.NEW_DELIVERABLE_SHARES) == 100  # fmt: skip
    assert (
        normalize_answer("The new strike price would be $50.", DerivedField.ADJUSTED_STRIKE) == 50
    )
    assert normalize_answer("$50 (from $75 / 1.5)", DerivedField.ADJUSTED_STRIKE) == (
        "$50 (from $75 / 1.5)"
    )


def test_leading_yes_or_no_in_a_sentence():
    assert normalize_answer("No, the strike prices were not adjusted.", F.STRIKE_CHANGES) is False
    assert normalize_answer("Yes - reduced by $5.00", F.STRIKE_CHANGES) is True
    assert normalize_answer("Nothing changed", F.STRIKE_CHANGES) == "Nothing changed"
