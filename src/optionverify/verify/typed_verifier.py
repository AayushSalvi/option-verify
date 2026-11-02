"""V2: typed verifier.

Phase 14.

TODO
- Parse the cited memo into typed fields with regex/rules (ratio, deliverable, strike rule,
  multiplier, effective date, symbol); normalize units and dates.
- Recompute derived values with calc/; compare to the asserted answer.
- Withhold if extraction fails or is ambiguous. Calibrate the threshold on dev only.
"""
