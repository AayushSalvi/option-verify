# OptionVerify

DSC 261 (Responsible Data Science), UCSD.
Team: Eunbeen Jung, Aayush Salvi, Ethan Lin, Alexander Nishio, Ivan Luc.

When do LLMs hallucinate option contract terms despite having the official OCC memo,
and can independent verification reduce those hallucinations without simply refusing more?

- **Topic:** Hallucination / RAG
- **Model:** frozen Qwen3-8B / 32B on vLLM, thinking on/off
- **Experiments:** E1 Evidence × Thinking, E2 Memo vs. Memory, E3 Independent Verification, E4 Prompting

## Setup

```bash
uv sync
uv run pytest -q
# on the GPU server:
bash scripts/serve_8b.sh
```

Docs:
- Design: `docs/PROJECT.md`
- Build order: `docs/ROADMAP.md`
- Rules for Claude Code: `CLAUDE.md`
