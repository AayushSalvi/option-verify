"""Compute derived answers from a gold record (docs/DOMAIN.md "Derived questions").

Every rule is read from the event's gold fields, never from hardcoded split math, so the
memo stays the source of truth. A derived value is UNKNOWN when the rule it needs is
missing or unanswerable. Never guess (README rule 7).
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

from optionverify.schemas import UNKNOWN, EventGold, FieldName

# DOMAIN.md: rounding precision comes from the memo; if it isn't stated, use 3 decimals.
DEFAULT_STRIKE_DECIMALS = 3

Number = int | float
Result = Number | str  # a number, or UNKNOWN

_RULE_RE = re.compile(r"^(divide|reduce) by (\d+(?:\.\d+)?)$")


def _known(gold: EventGold, name: FieldName) -> object | None:
    """The field's value, or None when the memo doesn't state it."""
    fg = gold.fields[name]
    return fg.value if fg.answerable else None


def _round_half_up(value: Decimal, decimals: int) -> float:
    return float(value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def strike_from_rule(strike: Number, rule: str, decimals: int = DEFAULT_STRIKE_DECIMALS) -> Result:
    """Apply a memo's strike rule (`divide by N`, `reduce by D`, `none`) to a strike.

    Pure: takes the rule itself, so it works from a gold record or from values an agent read
    out of a memo. UNKNOWN for an unparseable rule or a non-positive result."""
    rule = rule.strip().lower()
    if strike <= 0:
        return UNKNOWN
    k = Decimal(str(strike))
    if rule == "none":
        return _round_half_up(k, decimals)
    m = _RULE_RE.match(rule)
    if not m:
        return UNKNOWN
    amount = Decimal(m[2])
    if m[1] == "divide":
        return UNKNOWN if amount == 0 else _round_half_up(k / amount, decimals)
    result = k - amount
    return _round_half_up(result, decimals) if result > 0 else UNKNOWN


def _exact(value: Decimal) -> Number:
    return int(value) if value == value.to_integral_value() else float(value)


def contracts_from_ratio(contracts: Number, contracts_per_original: Number) -> Result:
    """`contracts * contracts_per_original`."""
    if contracts <= 0 or contracts_per_original <= 0:
        return UNKNOWN
    return _exact(Decimal(str(contracts)) * Decimal(str(contracts_per_original)))


def shares_from_position(contracts: Number, deliverable: Number) -> Result:
    """Total shares delivered by `contracts` contracts of `deliverable` shares each."""
    if contracts <= 0 or deliverable <= 0:
        return UNKNOWN
    return _exact(Decimal(str(contracts)) * Decimal(str(deliverable)))


def adjusted_strike(
    gold: EventGold, strike: Number, decimals: int = DEFAULT_STRIKE_DECIMALS
) -> Result:
    """Strike after the adjustment, using the rule in the gold record."""
    rule = _known(gold, FieldName.STRIKE_DIVISOR_OR_REDUCTION)
    return strike_from_rule(strike, rule, decimals) if isinstance(rule, str) else UNKNOWN


def adjusted_contracts(gold: EventGold, contracts: int = 1) -> Result:
    """Contracts held after the adjustment: `contracts * contracts_per_original`."""
    per = _known(gold, FieldName.CONTRACTS_PER_ORIGINAL)
    if not isinstance(per, int | float) or isinstance(per, bool):
        return UNKNOWN
    return contracts_from_ratio(contracts, per)


def deliverable_shares(gold: EventGold) -> Result:
    """Shares delivered per adjusted contract, as stated in the memo."""
    shares = _known(gold, FieldName.NEW_DELIVERABLE_SHARES)
    if not isinstance(shares, int | float) or isinstance(shares, bool):
        return UNKNOWN
    return shares


def position_shares(gold: EventGold, contracts: int = 1) -> Result:
    """Total shares controlled after the adjustment by a position that started as
    `contracts` original contracts: adjusted contracts * deliverable shares."""
    n = adjusted_contracts(gold, contracts)
    d = deliverable_shares(gold)
    if n == UNKNOWN or d == UNKNOWN:
        return UNKNOWN
    return shares_from_position(n, d)
