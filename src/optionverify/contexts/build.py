"""Build the ordered list of (source_id, text) documents per question and condition.

Phase 7. Command: `ov build-contexts --exp e1`.

TODO
- Conditions: none, correct, correct+4.
- correct+4: 4 distractors from data/distractors/ (one of each kind where possible),
  correct memo position balanced over 1-5, fixed seed.

Done when: tests confirm position balance, that correct+4 always contains the correct
memo exactly once, and that rebuilding with the same seed gives identical output.
"""
