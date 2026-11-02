"""Parse the model's JSON answer and normalize values.

Phase 9. Spec: EVALUATION.md section 1.

TODO
- Strip code fences; take the LAST top-level JSON object in `content`
  (never parse reasoning_content).
- Parse failure -> invalid_json; hit max_tokens -> truncated. Both stay in every denominator.
- Normalize: numbers (strip $, commas, "shares"), booleans, ratios ("A-for-B"),
  dates (YYYY-MM-DD via dateutil), any case of "unknown" -> UNKNOWN.
"""
