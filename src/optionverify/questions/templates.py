"""Question templates (docs/DATA.md section 4).

One template per field (lookup, negative and unanswerable questions share a field's template),
each with two paraphrases; `generate.py` picks one per question with a fixed seed. Every
question targets exactly one field. A template never contains the answer.

Placeholders: {ticker}, {event} (a phrase from EVENT_PHRASE), {ratio}, {strike}, {n}.
"""

# ruff: noqa: E501  (question prose is easier to read unwrapped)

from __future__ import annotations

from optionverify.schemas import DerivedField, EventType, FieldName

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
        "What is the contract multiplier for {ticker} options after {event}?",
        "After {event}, what multiplier applies to the adjusted {ticker} contracts?",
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


def event_phrase(event_type: EventType, ticker: str, qualifier: str = "") -> str:
    """ "the XYZ stock split", plus a qualifier ("announced March 3, 2015") when the same ticker
    has several events of this type and the plain wording would be ambiguous."""
    phrase = EVENT_PHRASE[event_type].format(ticker=ticker)
    return f"{phrase} {qualifier}" if qualifier else phrase


def render_field(
    field: FieldName, paraphrase: int, event_type: EventType, ticker: str, qualifier: str = ""
) -> str:
    return FIELD_TEMPLATES[field][paraphrase].format(
        ticker=ticker, event=event_phrase(event_type, ticker, qualifier)
    )


def render_derived(
    field: DerivedField, paraphrase: int, ticker: str, context: str, **values: object
) -> str:
    return DERIVED_TEMPLATES[field][paraphrase].format(ticker=ticker, context=context, **values)
