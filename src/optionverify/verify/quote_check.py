"""V1: quote-check verifier.

Phase 14.

TODO
- Keep only if source_id was in context AND the quote fuzzy-matches inside that document
  (rapidfuzz partial_ratio >= 90) AND the normalized answer appears in the quote.
"""
