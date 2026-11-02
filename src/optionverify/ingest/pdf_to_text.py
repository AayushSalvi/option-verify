"""Turn memo PDFs into text plus an offset map.

Phase 3. Command: `ov ingest`.

TODO
- Extract text page by page with pdfplumber.
- Strip header/footer lines that repeat on >= 50% of pages.
- Write data/text/{memo_id}.txt and data/text/{memo_id}.offsets.json (page -> char offsets),
  so gold evidence spans can point back to the source.
- Do the same for distractor memos -> data/distractors/text/.

Done when: every memo has a .txt and .offsets.json, a test round-trips an offset back to
the right text, and 3 memos have been spot-checked by eye.
"""
