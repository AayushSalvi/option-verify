"""Score parsed answers against gold.

Phase 9. Command: `ov score --run runs/e1/<run_id>`.

TODO
- Correctness labels: correct, hallucinated, correct_abstain, over_abstain,
  invalid_json, truncated.
- Support labels (scored separately): supported, unsupported, n/a.
- Write runs/{exp}/{run_id}/scored.parquet.
"""
