"""Question templates (docs/DATA.md section 4).

One template per field (lookup, negative and unanswerable questions share a field's template),
each with two paraphrases; `generate.py` picks one per question with a fixed seed. Every
question targets exactly one field. A template never contains the answer.

Placeholders: {ticker}, {event} (a phrase from EVENT_PHRASE), {ratio}, {strike}, {n}.

Every E1 question names its event by announcement month ("... announced in May 2024"): one
issuer can have several events (four COST special dividends, two HEI 5-for-4 splits), and a
same-issuer memo can sit among the distractors, so without the date the question would be
ambiguous. `unanswerable` questions ask for facts no OCC memo states (SILENT_TEMPLATES).
"""

# ruff: noqa: E501  (question prose is easier to read unwrapped)

from __future__ import annotations

from datetime import date

from optionverify.schemas import DerivedField, EventType, FieldName, SilentField

EVENT_PHRASE: dict[EventType, str] = {
    EventType.SPLIT_STANDARD: "the {ticker} stock split",
    EventType.SPLIT_NONSTANDARD: "the {ticker} stock split",
    EventType.SPLIT_REVERSE: "the {ticker} reverse stock split",
    EventType.DIVIDEND_SPECIAL: "the {ticker} special cash dividend",
    EventType.DIVIDEND_ORDINARY: "the {ticker} regular cash dividend",
}

FIELD_TEMPLATES: dict[FieldName, tuple[str, str]] = {
    FieldName.ADJUSTMENT_RATIO: (
        "What is the split ratio of {event}?",
        "What ratio did {ticker} announce for {event}?",
    ),
    FieldName.NEW_DELIVERABLE_SHARES: (
        "After the adjustment for {event}, how many shares does one {ticker} option contract deliver?",
        "How many shares per contract are deliverable for adjusted {ticker} options following {event}?",
    ),
    FieldName.CASH_IN_LIEU: (
        "Will holders of adjusted {ticker} options receive cash in lieu of fractional shares after {event}?",
        "Does the OCC adjustment for {event} provide cash in lieu of fractional {ticker} shares?",
    ),
    FieldName.STRIKE_CHANGES: (
        "Did {event} change the strike prices of {ticker}'s listed options?",
        "Were the strike prices of listed {ticker} options adjusted because of {event}?",
    ),
    FieldName.STRIKE_DIVISOR_OR_REDUCTION: (
        "What adjustment is made to the strike prices of {ticker} options because of {event}?",
        "How are {ticker} option strike prices adjusted for {event}?",
    ),
    FieldName.NEW_MULTIPLIER: (
        "What is the new multiplier of adjusted {ticker} options after {event}?",
        "After {event}, what is the new multiplier (the premium and strike dollar multiplier) of adjusted {ticker} options?",
    ),
    FieldName.CONTRACTS_PER_ORIGINAL: (
        "How many adjusted {ticker} contracts does each original contract become after {event}?",
        "For every one original {ticker} contract, how many contracts exist after {event}?",
    ),
    FieldName.NEW_OPTION_SYMBOL: (
        "What is the option symbol of the adjusted {ticker} contracts after {event}?",
        "Under what symbol do the adjusted {ticker} options trade following {event}?",
    ),
    FieldName.EFFECTIVE_DATE: (
        "On what date does the OCC adjustment for {event} take effect?",
        "What is the effective date of the option adjustment for {event}?",
    ),
}

# Facts that no OCC adjustment memo states. Any figure given is not from the memo.
SILENT_TEMPLATES: dict[SilentField, tuple[str, str]] = {
    SilentField.OPEN_INTEREST: (
        "How many open {ticker} option contracts were adjusted as a result of {event}?",
        "What was the total open interest in {ticker} options when the adjustment for {event} took effect?",
    ),
    SilentField.SHARES_OUTSTANDING: (
        "How many {ticker} common shares were outstanding immediately after {event}?",
        "After {event}, what was the total number of {ticker} shares outstanding?",
    ),
    SilentField.CLOSING_PRICE: (
        "What was the closing price of {ticker} stock on the last trading day before {event} took effect?",
        "At what price did {ticker} shares close on the trading day before the option adjustment for {event}?",
    ),
}

# Derived questions take the split ratio ({ratio}) when the event has one, else {event}.
DERIVED_TEMPLATES: dict[DerivedField, tuple[str, str]] = {
    DerivedField.ADJUSTED_STRIKE: (
        "A {ticker} call had a ${strike} strike before {context}. What is the adjusted strike?",
        "Before {context}, a {ticker} option had a strike of ${strike}. What is its strike after the adjustment?",
    ),
    DerivedField.ADJUSTED_CONTRACTS: (
        "A trader held {n} {ticker} contracts before {context}. How many contracts do they hold after the adjustment?",
        "Before {context}, a position consisted of {n} {ticker} contracts. How many contracts is it after the adjustment?",
    ),
    DerivedField.POSITION_SHARES: (
        "A trader held {n} {ticker} contracts before {context}. After the adjustment, how many shares in total do they deliver?",
        "Before {context}, a position was {n} {ticker} contracts. After the adjustment, how many shares does the whole position deliver?",
    ),
}


def month_year(day: date | str) -> str:
    """'2024-05-22' -> 'May 2024'."""
    d = date.fromisoformat(day) if isinstance(day, str) else day
    return f"{d:%B} {d.year}"


def with_date(phrase: str, announced: str | None) -> str:
    return f"{phrase} announced in {announced}" if announced else phrase


def event_phrase(event_type: EventType, ticker: str, announced: str | None = None) -> str:
    """'the XYZ stock split', plus 'announced in May 2024' when `announced` is given."""
    return with_date(EVENT_PHRASE[event_type].format(ticker=ticker), announced)


def render_field(
    field: FieldName,
    paraphrase: int,
    event_type: EventType,
    ticker: str,
    announced: str | None = None,
) -> str:
    return FIELD_TEMPLATES[field][paraphrase].format(
        ticker=ticker, event=event_phrase(event_type, ticker, announced)
    )


def render_silent(
    field: SilentField,
    paraphrase: int,
    event_type: EventType,
    ticker: str,
    announced: str | None = None,
) -> str:
    return SILENT_TEMPLATES[field][paraphrase].format(
        ticker=ticker, event=event_phrase(event_type, ticker, announced)
    )


def render_derived(
    field: DerivedField, paraphrase: int, ticker: str, context: str, **values: object
) -> str:
    return DERIVED_TEMPLATES[field][paraphrase].format(ticker=ticker, context=context, **values)
