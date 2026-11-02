"""Expand a config into a request grid and run it.

Phase 8. Command: `ov run --config configs/e1.yaml --split dev`.

TODO
- Grid = questions x conditions x models x thinking x seeds.
- Run with the config's concurrency limit.
- Write runs/{exp}/{run_id}/raw.jsonl plus a copy of the config (with its hash).

Done when: a smoke test against the real server passes (reasoning_content empty with
thinking off, non-empty with it on), and re-running the same config makes zero new requests.
"""
