# OptionVerify

Course project for DSC 261 (Responsible Data Science), UCSD. Topic: **Hallucination / RAG**.

We study when an LLM hallucinates option contract terms even when it has the official
OCC memo, and whether an independent verifier can remove those hallucinations without
just refusing more. This is an **evaluation study on a frozen model**. Nothing gets trained.

## Read these first

| File | What it covers |
|---|---|
| `docs/PROJECT.md` | Research question, the 4 experiments, hypotheses, scope |
| `docs/DOMAIN.md` | How OCC adjusts option contracts for splits and dividends (needed for gold labels) |
| `docs/DATA.md` | Events, memos, gold labels, questions, distractors, schemas, file layout |
| `docs/EXPERIMENTS.md` | Exact conditions, prompts, and run counts for E1–E4 |
| `docs/EVALUATION.md` | Output format, scoring labels, metrics, statistics, plots |
| `docs/STRUCTURE.md` | Repo layout and what each module does |
| `docs/ROADMAP.md` | **Step-by-step build order with "done when" checks. Work through this in order.** |

## How to work in this repo

- Follow `docs/ROADMAP.md` phase by phase. Don't start a phase until the previous one's
  "done when" checks pass.
- Before writing code for a phase, read the doc sections it links to.
- Keep it simple. Plain Python modules, a Typer CLI, YAML configs, JSONL/Parquet files.
  No web app, no database. The core pipeline uses no agent framework; the optional agent
  extension lives only in `src/optionverify/agent/` (`uv sync --extra agent`, LangGraph). The TA explicitly said simple controlled
  experiments beat a complex system.
- Every function that touches data gets a unit test with a tiny fixture in `tests/fixtures/`.
- Make every run reproducible from `(config, seed)`. Log the config hash with every output.

## Hard rules (do not break these)

1. **Gold labels never reach the model or the verifier.** Questions and answer keys live in
   separate files. Inference and verification code must not import or read `data/gold/`
   or `data/questions/answers.jsonl`. Only `scoring/` reads gold.
2. **Counterfactual memos are kept separate from authentic ones.** Store them only under
   `data/counterfactual/`, mark them `"authentic": false` in metadata, and never overwrite
   or mix them into `data/text/`. The prompt the model sees is identical for authentic
   and altered memos. Never tell the model which one it got.
3. **Dev/test split is by event.** All questions, memos, and variants for an event go to
   the same split. Prompts, parsers, and verifier thresholds are tuned on dev only and
   frozen before scoring test.
4. **Never silently drop failures.** Invalid JSON, timeouts, and truncated outputs are
   recorded with a label and counted in denominators.
5. **The model is frozen.** Same checkpoint, tokenizer, chat template, and decoding settings
   per mode for every run. Thinking on/off is the `enable_thinking` flag, nothing else.
6. **Derived answers come from code, not an LLM.** New strikes, contract counts, and so on
   come from `calc/contract_calc.py`, checked against the memo.
7. **Don't guess OCC rules.** If a memo is ambiguous, the gold value is `UNKNOWN` with a
   note. `docs/DOMAIN.md` describes the usual cases, but the memo always wins.

## Stack

Python 3.11, `uv` for environments, `pydantic` v2, `typer`, `pyyaml`, `pdfplumber`,
`rapidfuzz`, `pandas`, `pyarrow`, `numpy`, `scipy`, `matplotlib`, `openai` (client for
the vLLM OpenAI-compatible server), `pytest`. vLLM runs on the GPU server, not locally.

## Common commands (once built)

```bash
uv sync
uv run pytest -q
uv run ov ingest            # PDFs -> text with offsets
uv run ov validate-gold     # check gold JSON against schema
uv run ov make-questions    # questions.jsonl + answers.jsonl
uv run ov build-contexts --exp e1
uv run ov run --config configs/e1.yaml --split dev
uv run ov score --run runs/e1/<run_id>
uv run ov analyze --exp e1
```
