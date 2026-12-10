# OptionVerify

DSC 261 (Responsible Data Science), UCSD.
Team: Eunbeen Jung, Aayush Salvi, Ethan Lin, Alexander Nishio, Ivan Luc, Aditya Iyer.

> **When do LLMs hallucinate option contract terms despite having the official OCC memo,
> and can independent verification reduce those hallucinations without simply refusing more?**

When a company splits its stock or pays a special dividend, the Options Clearing Corporation
(OCC) publishes a memo that fixes how existing option contracts change: new strike, shares per
contract, contract multiplier, option symbol, effective date. Every term is an exact value
that code can check, which makes these memos a clean testbed for hallucination with retrieval.

- **Topic:** Hallucination / RAG. An evaluation study on frozen models; nothing is trained.
- **Models:** Qwen3-8B and Qwen3-32B served with vLLM, thinking on and off.
- **Status:** E1, E2 and E3 have been run on the held-out test split. E4 and the optional
  extensions are built and tested but not run yet (see [What's not run yet](#whats-not-run-yet)).

Full write-up with every table: [`results/SUMMARY.md`](results/SUMMARY.md).
Midterm report: [`docs/report/option_verify_midterm_report.pdf`](docs/report/option_verify_midterm_report.pdf).

## Key findings

1. **The memo matters most, but the model still makes mistakes when it has it.** With the
   correct memo, accuracy on answerable questions is 80–88%; without it, 3–38%. Even with the
   memo, 4.9–15.6% of all questions get a wrong answer, and 21–33% of answers cite a quote that
   doesn't back the value.
2. **Thinking without a memo makes the small model guess.** Qwen3-8B answers 55% of questions
   instead of 10.5%, and its hallucination rate rises by **+25.1 points** [+17.6, +32.9]. With
   a memo, thinking helps a little (1–5 points less hallucination, intervals touch zero).
3. **Look-alike memos barely matter.** Adding four confusable memos changed hallucination by
   at most ±2.2 points, none significant. Qwen3-32B hallucinates about half as often as 8B
   with a memo (4.9–7.8% vs. 10.5–15.6%).
4. **A typed checker removes almost every wrong answer at a small cost.** The typed checker
   (V2) reads the cited memo's fields and redoes the arithmetic. It removes **98–100% of wrong
   answers** and withholds about **2% of correct ones**. A quote checker (V1) removes 87–96% of
   wrong answers but also 17–23% of correct ones. V2 beats V1 at every quote-match threshold
   from 50 to 100.
5. **The memo always wins over memory, even when the memo is wrong.** In all 1,440
   memo-conditioned E2 answers, 720 of them with a deliberately altered memo, both models
   followed the memo: a 50-for-1 split, 1,000 shares per contract, a date moved by a year. The
   models' own memory of these events was weak (8B said UNKNOWN to 92% of closed-book
   questions; 32B's confident answers were all wrong).
6. **Checkers verify support, not truth.** V2 approved every answer that followed an altered
   memo. A checker protects against misreading the source, not against a wrong source.

**Takeaway:** use the LLM as a fast first reader with a deterministic typed check behind it,
and validate the source document itself (right issuer, right event, genuine OCC memo), because
no checker here can tell a wrong memo from a right one.

### Headline numbers

E3, pooled over both models, thinking modes and memo conditions (3,288 saved E1 answers;
95% CIs from an event-level bootstrap):

| Checker | Coverage | Selective risk (wrong share of answers given) |
|---|---|---|
| V0: no checker | 75.8% [73.3, 78.0] | 12.8% [8.6, 17.3] |
| V1: quote check | 53.9% [49.3, 58.5] | 1.8% [0.7, 3.1] |
| V2: typed check | 64.8% [59.4, 69.7] | 0.2% [0.0, 0.6] |

| E1: hallucination rate, test split | 8B off | 8B on | 32B off | 32B on |
|---|---|---|---|---|
| No memo | 8.3% | 33.3% | 26.8% | 33.6% |
| Correct memo | 14.4% | 10.9% | 6.3% | 4.9% |
| Correct memo + 4 look-alikes | 15.6% | 10.5% | 7.8% | 7.1% |

Without a memo, a low hallucination rate mostly means the model refused: 8B with thinking off
answers only 10.5% of questions. That is why every result is reported with coverage and
selective risk.

| E1: hallucination and coverage | E3: risk vs. coverage |
|---|---|
| ![E1 main figure](results/figures/e1_main.png) | ![E3 risk-coverage](results/figures/e3_risk_coverage.png) |

E2 figure: [`results/figures/e2_main.png`](results/figures/e2_main.png) (every point is 100%).

## Experiments

| ID | Experiment | What varies | Status |
|---|---|---|---|
| E1 | Evidence × thinking | memo {none, correct, correct + 4 look-alikes} × thinking {off, on} × model {8B, 32B} × 3 seeds | Run: 4,932 test answers, 0 failures |
| E2 | Memo vs. memory | real vs. altered memo (small / large edit) × thinking × model, plus a 5-sample closed-book probe | Run: 1,020 requests per model |
| E3 | Independent verification | V0 vs. V1 vs. V2 on the same saved E1 answers | Run (no GPU needed) |
| E4 | Prompt wording (secondary) | direct / cautious / quote-first prompts | Built, not run |

## Data

| Item | Count |
|---|---|
| OCC corporate-action events, 2015–2025 | 36 (28 test, 8 development; split by event) |
| Event types | standard splits, 3-for-2 style splits, reverse splits, special and ordinary dividends |
| Answer-key labels | 324 (9 contract terms per event, each tied to an exact memo quote) |
| Questions | 175 (137 test): lookup, calculation, negative control, unanswerable |
| Look-alike memos (distractors) | 134 real OCC memos: same week, superseded, look-alike ticker, same issuer |
| Altered memos (E2) | 80, for 15 events; each edit keeps the memo internally consistent |

Two independent LLM labeling passes agreed on 319 of 324 labels (98.5%), and a third blind pass
matched all 324. Calculated answers (new strike, contract count, total shares) come from code,
never from an LLM. Before the test run, an 8-event development pilot found wording and
normalization bugs, which were fixed. Prompts, questions, contexts, parser, scorer, checker
rules and decoding were then frozen under the git tag `freeze-v1`. Test-split runs refuse to
start if a frozen file changed ([`results/FREEZE.md`](results/FREEZE.md)).

## Limitations

- The answer key comes from LLM labeling passes reconciled by a non-specialist, not from a
  finance expert.
- V2's memo-reading rules were checked against all 36 memos, not only the development events,
  so its numbers may be optimistic. It also can't read some layouts, such as GE's two-part
  deliverable.
- E2 edits are synthetic and internally consistent, and adoption was 100% everywhere, so E2
  can't show what would make a model reject a memo.
- Decoding settings change with thinking mode, so thinking effects include that change.
- One model family, 28 test events (11 for E2), and 4 of the 5 special dividends are Costco.

## What's not run yet

These are built and unit-tested against a fake server but have not been run on a GPU. Commands
are in [`docs/RUNBOOK.md`](docs/RUNBOOK.md) and [`docs/GPU_RUN_HANDOFF.md`](docs/GPU_RUN_HANDOFF.md).

- **E4** prompt wording (`configs/e4.yaml`, `ov analyze --exp e4`).
- **BM25 end-to-end retrieval** for E1 (`configs/e1_bm25.yaml`, `ov bm25-report`).
- **V3 MiniCheck** as a third checker (`uv sync --extra v3`, `ov v3-score`).
- **FaithEval** subset (`ov faitheval-fetch`).
- **Tool-using agent** with the same checkers (`uv sync --extra agent`, `ov run-agent`).
- Demos: `ov ask` (retrieve, answer, check) and `ov mcp-serve` (memo search, calculator and
  checkers as MCP tools; `uv sync --extra mcp`).

## Setup and reproduction

Install [uv](https://docs.astral.sh/uv/) (`pip install uv` works), then:

```bash
uv sync                 # .venv with Python 3.11 and all dependencies
uv run pytest -q        # unit tests, no GPU needed
uv run ov --help        # every pipeline command
```

Rebuild every committed table and figure from the saved runs (no GPU, no model requests):

```bash
bash scripts/reproduce_results.sh
```

Re-running the models needs a vLLM server on a GPU machine. The full command order is in
[`docs/RUNBOOK.md`](docs/RUNBOOK.md). In short:

```bash
uv run ov run --config configs/e1_8b.yaml --split test      # then configs/e1_32b.yaml
uv run ov score   --run runs/e1/<run_id>
uv run ov verify  --run runs/e1/<run_id>                     # E3 checkers on the saved answers
uv run ov analyze --exp e1 --run runs/e1/<run_id>            # E1 tables, figure, cases
uv run ov e3-report --run runs/e1/<run_id>                   # E3 tables, curve, figure
uv run ov run --config configs/e2_both.yaml --split test
uv run ov e2-report --run runs/e2/<run_id>                   # E2 tables, figure, cases
```

Run IDs for the reported results are listed in `results/SUMMARY.md` §9.

## How the pipeline fits together

```
memo PDFs ──ingest──▶ text + offsets ──(labeling passes)──▶ gold/*.json
                                  │
                     make-questions ─▶ questions.jsonl  +  answers.jsonl (gold, scoring only)
                                  │
       build-contexts (none / correct / correct+4)  ·  make-counterfactuals (E2)
                                  │
                  run (vLLM, thinking on/off, seeds) ─▶ raw.jsonl
                                  │
                       parse ─▶ parsed.jsonl
                     │                          │
           verify (E3, no gold)            score (reads gold)
                     └──────────▶ scored.parquet ─▶ analyze / e2-report / e3-report
                                                    ─▶ results/tables, figures, failures
```

## Repository layout

```
configs/            models.yaml (endpoints, decoding per mode); e1–e4 and per-model run configs
prompts/            answer, closed-book, agent and E4 prompts
data/               events, memo text, gold labels, questions, contexts, distractors,
                    counterfactual memos, splits.json
src/optionverify/
  cli.py            the `ov` command
  schemas.py        pydantic models and enums for every record type
  config.py         YAML -> typed config, config hash
  freeze.py         refuses test-split runs if a frozen file changed since freeze-v1
  ingest/           PDF -> text + offsets
  gold/             annotation template, validation, agreement, merge, human check
  calc/             exact derived answers (new strike, contracts, shares)
  questions/        templates + question/answer generation
  contexts/         none / correct / correct+4 contexts, BM25 retrieval
  counterfactual/   consistent edited memos for E2 (authentic=false)
  inference/        vLLM client (thinking toggle, cache) + E1/E2/E4 run grids
  parsing/          JSON extraction + value normalization
  scoring/          correctness + support labels (the ONLY place that reads gold)
  verify/           V1 quote check, V2 typed check
  memo_fields.py    typed field extraction from a memo (used by V2)
  analysis/         bootstrap CIs, metrics, E1–E4 reports, risk-coverage, plots
  v3/, faitheval/   optional MiniCheck checker and FaithEval subset
  agent/            optional tool-using agent (LangGraph)
  ask.py, mcpserver/  demos: `ov ask` and `ov mcp-serve`
tests/              unit tests with small fixtures (tests/fixtures/)
scripts/            preflight checks, reproduce_results.sh
runs/               raw experiment outputs (gitignored)
results/            SUMMARY.md, FREEZE.md, tables/, figures/, failures/
docs/               project plan, domain notes, data, experiments, evaluation, runbook,
                    handoffs, report/
```

## Docs

| File | What it covers |
|---|---|
| [`docs/PROJECT.md`](docs/PROJECT.md) | Research question, experiments, hypotheses, scope |
| [`docs/DOMAIN.md`](docs/DOMAIN.md) | How OCC adjusts option contracts for splits and dividends |
| [`docs/DATA.md`](docs/DATA.md) | Events, memos, gold labels, questions, distractors, schemas |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Conditions, prompts and run counts for E1–E4 |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | Output format, scoring labels, metrics, statistics |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | Exact command order on a GPU machine |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | The phase-by-phase build order |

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
