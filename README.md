# OptionVerify

DSC 261 (Responsible Data Science), UCSD.
Team: Eunbeen Jung, Aayush Salvi, Ethan Lin, Alexander Nishio, Ivan Luc, Aditya Iyer.

> **When do LLMs hallucinate option contract terms despite having the official OCC memo,
> and can independent verification reduce those hallucinations without simply refusing more?**

- **Topic:** Hallucination / RAG
- **Model:** frozen Qwen3-8B / 32B served with vLLM, thinking on/off. Nothing gets trained.
- **Experiments:** E1 Evidence × Thinking, E2 Memo vs. Memory, E3 Independent Verification,
  E4 Prompting

> **Status:** skeleton only. Every module is an empty file whose docstring says what to
> build, which phase it belongs to, and when it counts as done. We fill it in phase by phase.

## Setup

Install [uv](https://docs.astral.sh/uv/) (`pip install uv` works), then:

```bash
uv sync                 # creates .venv with Python 3.11 and all dependencies
uv run pytest -q        # smoke tests should pass
uv run ov --help        # lists every pipeline command, tagged with its phase
```

vLLM runs on the GPU server, not locally (Phase 8).

> **Running on a GPU?** See [`docs/RUNBOOK.md`](docs/RUNBOOK.md) for the exact command order.
>
> **Doing the human check of the gold labels (Phase 4)?** See
> [`docs/PHASE4_HANDOFF.md`](docs/PHASE4_HANDOFF.md).

## How the pipeline fits together

```
PDFs ──ingest──▶ text + offsets ──(humans annotate)──▶ gold/*.json
                                  │
                     make-questions ─▶ questions.jsonl  +  answers.jsonl (gold, scoring only)
                                  │
            build-contexts (none / correct / correct+4 / counterfactual)
                                  │
                  run (vLLM, think on/off, seeds) ─▶ raw.jsonl
                                  │
                       parse ─▶ parsed.jsonl
                     │                          │
           verify (E3, no gold)            score (reads gold)
                     └──────────▶ scored.parquet ─▶ analyze ─▶ tables, figures
```

## Repository layout

```
configs/            models.yaml (endpoints, decoding per mode), e1.yaml ... e4.yaml
prompts/            system/user prompts; E4 prompt variants
data/               events.csv (to be filled), memo text, gold, questions, distractors
src/optionverify/
  cli.py            `ov` command; each command points at the phase that builds it
  schemas.py        pydantic models + enums for every record type
  config.py         YAML -> typed config, config hash
  ingest/           PDF -> text + offsets
  gold/             annotation template, validation, agreement, merge
  calc/             deterministic derived answers (new strike, contracts, shares)
  questions/        templates + question/answer generation
  contexts/         none / correct / correct+4 contexts, BM25 retrieval
  counterfactual/   edited memos for E2 (authentic=false)
  inference/        vLLM client (thinking toggle, cache) + run grid
  parsing/          JSON extraction + value normalization
  scoring/          correctness + support labels (ONLY place that reads gold)
  verify/           V1 quote check, V2 typed verifier, V3 MiniCheck (optional)
  analysis/         bootstrap CIs, metrics, risk-coverage, plots
tests/              one test file per module (each lists what to test);
  fixtures/         2 fictional memos (2-for-1, 3-for-2) + matching gold, 4 questions:
                    worked examples of every data file format
runs/               experiment outputs (gitignored)
results/            tables/, figures/, failures/
```

## Build order

Work through the phases in order. Don't start a phase until the previous one's
"done when" check passes. **[HUMAN]** phases need people, not code.

| Phase | What | Where | Done when |
|---|---|---|---|
| 0 | Repo setup | everything | `uv sync && uv run pytest -q` passes, `ov --help` works ✅ |
| 1 | Schemas + config | `schemas.py`, `config.py` | fixtures load; bad records raise |
| 2 | Event list + memos **[HUMAN]** | `data/events.csv`, `ov check-events` | 30–40 events, PDFs present, `splits.json` committed |
| 3 | Ingest | `ingest/` | every memo has `.txt` + `.offsets.json` |
| 4 | Gold annotation **[HUMAN]** | `gold/` | every event has validated gold; agreement table saved |
| 5 | Calculator | `calc/` | tests cover every event type |
| 6 | Questions | `questions/` | 120–200 questions, all qtypes, no answer leak |
| 7 | Contexts | `contexts/` | balanced positions, deterministic |
| 8 | Inference | `inference/` | smoke test on server; reruns are all cache hits |
| 9 | Parse + score | `parsing/`, `scoring/` | all labels tested; gold-leak test passes |
| 10 | Statistics | `analysis/bootstrap.py`, `metrics.py` | CI coverage test ~90–99% |
| 11 | E1 pilot on dev, then freeze | | < 5% scorer mistakes; tag `freeze-v1` |
| 12 | E1 full run on test | `analysis/` | `results/figures/e1_main.pdf` + tables with CIs |
| 13 | E2 | `counterfactual/` | E2 figure + tables; probe stability reported |
| 14 | E3 | `verify/` | E3 figure; errors removed/kept/false rejection with CIs |
| 15 | E4 (secondary) | `prompts/e4_*` | E4 table |
| 16 | Write-up support | `results/SUMMARY.md` | every figure reproducible from `runs/` |

To pick up a phase: make a branch, open the modules listed above, follow the TODO in each
docstring, fill in the matching test file, check "done when", then open a PR.

## Rules (please don't break these)

1. **Gold labels never reach the model or the verifier.** Only `scoring/` reads
   `data/gold/` or `answers.jsonl`. Questions and answers live in separate files.
2. **Counterfactual memos stay separate** under `data/counterfactual/`, marked
   `"authentic": false`. The model is never told which kind of memo it got.
3. **Dev/test split is by event.** Tune prompts, parsers, and thresholds on dev only,
   then freeze before scoring test.
4. **Never silently drop failures.** Invalid JSON, timeouts, and truncated outputs get a
   label and stay in every denominator.
5. **The model is frozen.** Thinking on/off is the `enable_thinking` flag, nothing else.
6. **Derived answers come from code** (`calc/`), never from an LLM.
7. **Don't guess OCC rules.** If a memo is ambiguous, the gold value is `UNKNOWN` with a note.

Also: keep it simple (plain modules, Typer CLI, YAML, JSONL/Parquet; no web app or
database), give every data-touching function a unit test with a tiny fixture, and log
the config hash with every run output so it's reproducible from `(config, seed)`.
