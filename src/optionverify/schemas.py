"""Pydantic v2 models for every record type, plus enums.

Phase 1. Spec: DATA.md, EVALUATION.md sections 1-2.

TODO
- Enums:
    EventType: split_standard, split_nonstandard, split_reverse, dividend_special,
               dividend_ordinary
    QType: lookup, derived, negative, unanswerable
    FieldName: adjustment_ratio, new_deliverable_shares, cash_in_lieu, strike_changes,
               strike_divisor_or_reduction, new_multiplier, contracts_per_original,
               new_option_symbol, effective_date
    Split: dev, test
    EvidenceLevel: none, correct, correct+4
    Labels: correct, hallucinated, correct_abstain, over_abstain, invalid_json, truncated;
            supported, unsupported, n/a; E2: context_adopted, prior_retained, abstain, other
- Models: Event, FieldGold, EventGold, Question, Answer, ContextItem, ModelOutput,
  ScoredAnswer, CounterfactualVariant (authentic must be false).

Done when: the files in tests/fixtures/ load into these models, and bad records
(missing field, wrong enum) raise errors in tests/test_schemas.py.
"""
