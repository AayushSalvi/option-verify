"""Tool-using agent extension (needs `uv sync --extra agent`).

A LangGraph graph over the same pieces as E1: BM25 retrieval, the exact calculator, and the
V1 quote check. The model stays frozen. The agent never sees labels or the answer key, and
derived values come from the calculator tools, never from the LLM.
"""
