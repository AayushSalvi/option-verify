"""Optional extra: a FaithEval subset (Salesforce/FaithEval-*-v1.0) through the E1 harness.

`data` fetches and samples items, writing the model-facing items and the answer key to separate
files (CLAUDE.md rule 1); inference/run.py reads only the items; `score` and `report` are the
scoring side and the only modules that read the answer key.
"""
