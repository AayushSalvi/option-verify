"""E2 (memo vs. memory). `run` builds and runs the grid and never sees a label; `label` is the
scoring side and is the only module here that reads the answer key.

This package sits outside scoring/, parsing/ and verify/ on purpose: those directories are frozen
by `freeze-v1`, and a new file in any of them would block every test-split run.
"""
