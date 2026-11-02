"""Compute derived answers from a gold record.

Phase 5. Spec: DOMAIN.md "Derived questions".

TODO
- adjusted_strike, adjusted_contracts, deliverable_shares, position_shares.
- Read each rule from the gold record (e.g. strike_divisor_or_reduction,
  contracts_per_original), never from hardcoded split math.
- Return "UNKNOWN" when the rule is missing.
- Rounding precision comes from the memo; if it isn't stated, use 3 decimals and note it.

Done when: tests/test_calc.py covers 2-for-1, 3-for-2, 1-for-10, a special dividend, and
the position-consistency check before/after a pure split.
"""
