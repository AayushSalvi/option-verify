"""Validate gold JSON files.

Phase 4. Command: `ov validate-gold`.

TODO
- Schema check against schemas.EventGold.
- `evidence` is an exact substring of data/text/{memo_id}.txt, and text[start:end] == evidence.
- answerable=false means value "UNKNOWN" and no evidence.
"""
