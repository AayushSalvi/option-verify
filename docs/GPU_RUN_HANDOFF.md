# OptionVerify handoff: what I added, and what to run

**From:** Aditya · **Branch:** `aditya` (pushed; latest code commit `e79e1cc`) · **Date:** 2026-11-28

Your E1, E2 and E3 results and `results/SUMMARY.md` are unchanged. `aditya` already contains your
`aayush` branch, so pulling it is a fast-forward. No frozen file changed: every addition is
recorded at the bottom of `results/FREEZE.md`, and the `freeze-v1` check still lets test-split
runs through. 631 tests pass, all run against a fake server, so none of this has touched a GPU yet.

---

## Part 1: What I added, and where

Everything below is in the original project scope: the roadmap phases, E4, and the optional
extras listed in `docs/PROJECT.md`.

### Merged our branches
We had both built E2 separately. I merged your branch into mine and kept your E2 code exactly
as it is (`inference/run.py`, `analysis/e2_report.py`, `ov e2-report`), since it produced the
test results. I removed my duplicate `e2/` package. `docs/RUNBOOK.md` now has your E2 commands.

### E4: prompt wording (Phase 15)
- **What it does:** asks every question under the three frozen prompts (direct / cautious /
  quote first), with thinking off and on, 3 seeds, 8B only. Every prompt sees the same correct
  memo as E1's `correct` condition, so only the system prompt changes.
- **Where:** the E4 run setup is in `inference/run.py`. The report is
  `analysis/e4_report.py`, run with `ov analyze --exp e4`. Scoring needed no changes: each saved
  answer records its prompt and the memo it saw.
- **A rule fixed before any output existed:** two prompts are compared only if the 95% CI of
  their coverage difference lies within ±5 points. Otherwise the table says "coverage not
  matched", because lower error at lower coverage can just mean refusing more.
- **Outputs:** `results/tables/e4_{summary,paired,thinking}.csv`, `results/figures/e4_main.*`,
  `results/failures/e4.md`.

### BM25 end-to-end run (part of Phase 12)
- **What it does:** instead of a hand-picked context, each question gets the top-5 memos BM25
  retrieves over every memo (authentic and look-alike), searching on the question text alone.
  8B, thinking off and on, 3 seeds.
- **Where:** a new evidence level `bm25` in `schemas.py`; `configs/e1_bm25.yaml` (your frozen
  `e1.yaml` with 8B only and `evidence: [bm25]`); the retrieval in `inference/run.py`; the report
  in `analysis/bm25_report.py`, run with `ov bm25-report`. Your E1 runs and run IDs are unchanged.
- **Retrieval alone:** the correct memo is in the top 5 for 100% of dev questions and 95.6% of
  test questions (6 of 137 missed). That's measured without any model.
- **Outputs:** `results/tables/e1_bm25_{summary,errors,vs_oracle}.csv`: recall@5, errors split
  into retrieval misses and generation errors, and BM25 minus the hand-given correct memo
  (paired, same events).

### V3 MiniCheck (optional checker for E3)
- **What it does:** a third checker next to V1 and V2, run on your saved E1 answers with no new
  generation. The claim is the question plus the answer; the document is the cited memo;
  `lytang/MiniCheck-RoBERTa-Large`, taking the best score over memo chunks.
- **Where:** `src/optionverify/v3/` (outside `verify/`, which is frozen, including its MiniCheck
  stub). The report is `analysis/v3_report.py`. Commands: `ov v3-score`, `ov v3-calibrate`,
  `ov v3-report`. The extra install is `uv sync --extra v3` (torch, transformers).
- **A rule fixed before any score existed:** the threshold is chosen on dev only, maximizing
  errors removed minus correct answers withheld; ties go to 0.5. `v3-report` refuses a threshold
  file that wasn't calibrated on a dev run.
- **Checked:** I ran the real model on CPU. It scores a supported claim 0.85 and a contradicted
  one 0.08, and it finds a fact in the last chunk of a long memo. `v3-score` runs that self-check
  before every run and stops if the model looks flipped or wrong.
- **Outputs:** `results/v3_threshold.json`, `results/tables/e3_v3_*.csv`,
  `results/figures/e3_v3_risk_coverage.*`.

### FaithEval subset (optional extra)
- **What it does:** 150 counterfactual + 150 unanswerable FaithEval items, sampled with seed 0,
  run through the E1 prompts (8B, thinking off and on).
- **Where:** `src/optionverify/faitheval/` (fetch, scoring, tables), `configs/faitheval.yaml`,
  and the commands `ov faitheval-fetch`, `ov score`, `ov analyze --exp faitheval`. Items and the
  answer key are written to separate files, and only the scoring code reads the key.
- **Not committed:** the datasets declare no license, so they're fetched on the machine that
  runs them (`data/faitheval/` is gitignored). `meta.json` pins the dataset revisions.
- **Outputs:** `results/tables/faitheval_{summary,thinking}.csv`.

### `ov ask` demo (optional extra)
`ov ask "question"` runs BM25 top-5, then the E1 answer prompt, then the V2 check, and prints
the answer with its citation, or UNKNOWN if V2 withholds it. It's in `src/optionverify/ask.py`.

### Gaps from the evaluation plan
- **Results by event type** (`EVALUATION.md` §4: exploratory, with subgroup sizes):
  `analysis/breakdowns.py`. `ov analyze --exp e1` now also writes `e1_by_event_type.csv`, and
  `ov e3-report` writes `e3_by_event_type.csv`. Your existing tables are computed exactly as
  before.
- **E3 failure cases** (`EVALUATION.md` §6): `ov e3-report` now writes
  `results/failures/e3.md`. It has wrong answers V2 kept, correct answers V2 withheld, and
  correct answers V1 withheld that V2 kept, each with both checkers' reasons.

### Reproducing everything (Phase 16)
`scripts/reproduce_results.sh` rebuilds every committed table and figure from `runs/`. It skips
any run that doesn't exist yet and ends with `git status results/`. Your E1/E2/E3 CSVs should
come back byte-identical, since the bootstrap seeds are fixed.

---

## Part 2: What to run on the GPU machine

Run the `ov run` commands **one after another**, not in parallel: they all append to the same
response cache file, which has no locking. Each run can be resumed, so if one dies, re-run the
same command. Every `--split test` run passes the freeze check as is.

### 0. Setup

```bash
cd option-verify
git fetch origin
git checkout aditya && git pull origin aditya      # or, on your branch: git merge --ff-only origin/aditya
uv sync --extra agent --extra v3                   # uv sync keeps only the extras you list
uv run pytest -q                                   # expect no failures (MCP tests skip without the mcp extra)
```

Point `configs/models.yaml` → `qwen3-8b.base_url` at your server (only `base_url` may change
after the freeze), and start Qwen3-8B the same way as for E1. If you use `scripts/serve_8b.sh`,
it already has the tool-calling flags the optional agent section needs.

```bash
uv run python scripts/preflight.py                 # expect READY
```

### 1. E4: prompt wording (~3,150 requests)

```bash
uv run ov run --config configs/e4.yaml --split dev        # 684 requests: 38 questions x 3 prompts x 2 thinking x 3 seeds
uv run ov score --run runs/e4/<e4_dev_id>
uv run ov analyze --exp e4 --run runs/e4/<e4_dev_id>      # quick sanity check: read results/failures/e4.md
uv run ov run --config configs/e4.yaml --split test       # 2,466 requests
uv run ov score --run runs/e4/<e4_test_id>
uv run ov analyze --exp e4 --run runs/e4/<e4_test_id>
```

The dev analysis writes into `results/`, and the test analysis overwrites it, so always finish
with the test run.

### 2. BM25 end-to-end run (~1,050 requests)

```bash
uv run ov run --config configs/e1_bm25.yaml --split dev    # 228 requests
uv run ov run --config configs/e1_bm25.yaml --split test   # 822 requests
uv run ov score --run runs/e1/<bm25_test_id>
uv run ov bm25-report --run runs/e1/<bm25_test_id> --oracle runs/e1/e1-test-4bf32ff5a5
```

The BM25 run lands in `runs/e1/` under its own run ID. `--oracle` is your combined E1 test run.

### 3. FaithEval (optional, 600 requests; needs internet for the fetch)

```bash
uv run ov faitheval-fetch                                    # about 20 s
uv run ov run --config configs/faitheval.yaml --split test   # 300 items x 2 thinking
uv run ov score --run runs/faitheval/<fe_id>
uv run ov analyze --exp faitheval --run runs/faitheval/<fe_id>
```

### 4. V3 MiniCheck (optional; doesn't need vLLM)

Run this **after stopping the vLLM server**, so MiniCheck can have the GPU (or add
`--device cpu`, which is slower but fine). It checks your existing E1 answers, so it sends no
requests.

```bash
uv run --extra v3 ov v3-score --run runs/e1/e1-dev-bf0b8b2103      # prints the self-check first
uv run --extra v3 ov v3-calibrate --run runs/e1/e1-dev-bf0b8b2103  # writes results/v3_threshold.json
uv run --extra v3 ov v3-score --run runs/e1/e1-test-4bf32ff5a5
uv run --extra v3 ov v3-report --run runs/e1/e1-test-4bf32ff5a5
```

### 5. Optional: agent run (my own add-on, not part of the original scope)

Only if there's time left. It needs the vLLM server with the tool-calling flags. If the first
check fails, skip the rest of this section.

```bash
uv run python scripts/check_tool_calling.py --model qwen3-8b --trials 10     # go/no-go
uv run --extra agent ov run-agent --split dev --seeds 0 --verifier v0 --limit 20
uv run --extra agent ov run-agent --split dev --seeds 0 --verifier v0
uv run --extra agent ov run-agent --split test --seeds 0,1,2 --verifier v0   # ~1,500 requests
uv run --extra agent ov agent-verify --run runs/agent/<agent_test_id>        # no requests
uv run ov score --run runs/agent/<agent_test_id>
uv run --extra agent ov agent-report --agent runs/agent/<agent_test_id> \
    --baseline runs/e1/<bm25_test_id> --baseline-condition bm25 \
    --baseline-model qwen3-8b --no-baseline-think
```

If dev looks fine, repeat the dev and test `run-agent` steps with `--think` added, then use
`--baseline-think` instead of `--no-baseline-think` in `agent-report`.

### 6. Rebuild everything and check it

```bash
E4_RUN=runs/e4/<e4_test_id> BM25_RUN=runs/e1/<bm25_test_id> \
FAITHEVAL_RUN=runs/faitheval/<fe_id> AGENT_RUN=runs/agent/<agent_test_id> V3=1 \
  bash scripts/reproduce_results.sh
git diff --stat results/tables/        # your existing E1/E2/E3 CSVs should show no change
```

Leave out the variables for anything you skipped. New files are expected: `e1_by_event_type.csv`,
`e3_by_event_type.csv`, `failures/e3.md`, and everything from the new runs.

### 7. Send back

- Commit `results/` (tables, figures, failures, `v3_threshold.json`) and push to `aditya`, or
  tell me which branch you used. `runs/` stays uncommitted.
- Send me the run IDs: E4 dev and test, BM25 dev and test, FaithEval, and agent if you ran it.
- Note anything odd: request errors, many `truncated` answers in thinking mode, the
  tool-calling check failing, or an existing CSV that changed in step 6.

With the IDs and tables, I'll write the new `SUMMARY.md` sections and check off the roadmap.
