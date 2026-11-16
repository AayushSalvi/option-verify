"""Phase 5: the calculator reads rules from gold and returns UNKNOWN when they are missing."""

import copy
import json

import pytest

from conftest import FIXTURES, REPO_ROOT
from optionverify.calc.contract_calc import (
    adjusted_contracts,
    adjusted_strike,
    deliverable_shares,
    position_shares,
)
from optionverify.schemas import UNKNOWN, EventGold, EventType


def load(path) -> EventGold:
    return EventGold.model_validate(json.loads(path.read_text(encoding="utf-8")))


def gold(event_id: str) -> EventGold:
    return load(REPO_ROOT / "data" / "gold" / f"{event_id}.json")


def with_field(g: EventGold, name: str, value=None, answerable: bool = True) -> EventGold:
    """Copy of `g` with one field overwritten (or made unanswerable)."""
    raw = copy.deepcopy(g.model_dump(mode="json"))
    if answerable:
        raw["fields"][name].update(value=value, answerable=True)
    else:
        raw["fields"][name] = {
            "value": UNKNOWN,
            "answerable": False,
            "evidence": None,
            "offsets": None,
        }
    return EventGold.model_validate(raw)


# --- fixtures: 2-for-1 and (strike-unchanged) 3-for-2 ---------------------------------------


def test_two_for_one_fixture():
    g = load(FIXTURES / "gold" / "E901.json")
    assert adjusted_strike(g, 150) == 75.0
    assert adjusted_contracts(g, 3) == 6
    assert deliverable_shares(g) == 100
    assert position_shares(g, 3) == 600


def test_three_for_two_fixture_keeps_strike():
    g = load(FIXTURES / "gold" / "E902.json")
    assert adjusted_strike(g, 150) == 150.0
    assert adjusted_contracts(g, 3) == 3
    assert deliverable_shares(g) == 150
    assert position_shares(g, 3) == 450


# --- real gold: one case per event type -----------------------------------------------------


def test_standard_split_real_gold():
    g = gold("E005")  # 4-for-1
    assert adjusted_strike(g, 200) == 50.0
    assert adjusted_contracts(g, 2) == 8


def test_nonstandard_split_follows_memo_rule():
    g = gold("E002")  # 3-for-2: this memo divides the strike by 1.5 and delivers 150
    assert adjusted_strike(g, 60) == 40.0
    assert adjusted_strike(g, 50) == 33.333  # rounded to the default 3 decimals
    assert adjusted_contracts(g) == 1
    assert position_shares(g) == 150


def test_reverse_split():
    g = gold("E017")  # 1-for-20: strike and contract count unchanged, 5 shares delivered
    assert adjusted_strike(g, 40) == 40.0
    assert adjusted_contracts(g, 7) == 7
    assert deliverable_shares(g) == 5
    assert position_shares(g, 7) == 35


def test_special_dividend_reduces_strike():
    g = gold("E001")  # reduce by 5
    assert adjusted_strike(g, 100) == 95.0
    assert adjusted_contracts(g, 4) == 4
    assert position_shares(g, 4) == 400


def test_ordinary_dividend_changes_nothing_but_deliverable_is_unknown():
    g = gold("E007")  # negative control: rule is "none", deliverable not stated
    assert adjusted_strike(g, 80) == 80.0
    assert adjusted_contracts(g, 2) == 2
    assert deliverable_shares(g) == UNKNOWN
    assert position_shares(g, 2) == UNKNOWN


# --- UNKNOWN and edge cases -----------------------------------------------------------------


def test_missing_rule_returns_unknown():
    g = with_field(gold("E005"), "strike_divisor_or_reduction", answerable=False)
    assert adjusted_strike(g, 200) == UNKNOWN
    g = with_field(gold("E005"), "contracts_per_original", answerable=False)
    assert adjusted_contracts(g) == UNKNOWN
    assert position_shares(g) == UNKNOWN


def test_reduction_that_wipes_out_the_strike_is_unknown():
    g = gold("E001")  # reduce by 5
    assert adjusted_strike(g, 5) == UNKNOWN
    assert adjusted_strike(g, 3) == UNKNOWN


def test_invalid_inputs_are_unknown():
    g = gold("E005")
    assert adjusted_strike(g, 0) == UNKNOWN
    assert adjusted_strike(g, -10) == UNKNOWN
    assert adjusted_contracts(g, 0) == UNKNOWN


def test_rounding_is_half_up_and_precision_is_configurable():
    g = with_field(gold("E005"), "strike_divisor_or_reduction", "divide by 8")
    assert adjusted_strike(g, 1) == 0.125
    assert adjusted_strike(g, 1, decimals=2) == 0.13  # half-up, not banker's rounding
    assert adjusted_strike(g, 1.001, decimals=2) == 0.13


def test_rule_is_read_from_gold_not_from_event_type():
    # Same event type, different rule in the gold record -> different answer.
    g = with_field(gold("E005"), "strike_divisor_or_reduction", "divide by 5")
    assert g.event_type == EventType.SPLIT_STANDARD
    assert adjusted_strike(g, 100) == 20.0


# --- consistency across a split --------------------------------------------------------------


@pytest.mark.parametrize("event_id", ["E003", "E005", "E026", "E028", "E032", "E002", "E010"])
def test_forward_split_preserves_notional(event_id):
    """Strike x contracts x deliverable shares is unchanged by a pure forward split."""
    g = gold(event_id)
    strike, contracts = 120.0, 5
    before = strike * contracts * 100
    after = (
        adjusted_strike(g, strike, decimals=9)
        * adjusted_contracts(g, contracts)
        * deliverable_shares(g)
    )
    assert after == pytest.approx(before)


@pytest.mark.parametrize("event_id", ["E003", "E005", "E026", "E028", "E032"])
def test_standard_split_scales_share_exposure_by_ratio(event_id):
    g = gold(event_id)
    n = int(g.fields["contracts_per_original"].value)
    assert position_shares(g, 3) == 3 * 100 * n


def test_every_real_gold_record_yields_a_value_or_unknown():
    """Smoke over all events: no crashes, results are numbers or UNKNOWN, never negative."""
    for path in sorted((REPO_ROOT / "data" / "gold").glob("E[0-9][0-9][0-9].json")):
        g = load(path)
        for result in (
            adjusted_strike(g, 100),
            adjusted_contracts(g, 2),
            deliverable_shares(g),
            position_shares(g, 2),
        ):
            assert result == UNKNOWN or result > 0, path.name
