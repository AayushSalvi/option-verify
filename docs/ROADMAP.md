# Roadmap: build order

Work through the phases in order. Each phase lists what to build, which docs to read, and
**done when** checks. Don't move on until those pass. Mark phases done by checking the box.

Phases marked **[HUMAN]** need people (finding memos, annotating). Claude should build
the tooling and templates for them and then wait.

---

## Phase 0: Repo setup
- [ ] Create the layout from `STRUCTURE.md`: empty modules with docstrings, `pyproject.toml`
  with dependencies, console script `ov`, `.gitignore`.
- [ ] Add `pytest`, `ruff`. Create `tests/fixtures/` with 2 fake memos (one standard 2-for-1,
  one 3-for-2) written by hand, matching gold JSON, and 4 questions.
- [ ] `ov --help` lists all commands (stubs are fine).

**Done when:** `uv sync && uv run pytest -q` passes (even with only placeholder tests), and
`uv run ov --help` works.

## Phase 1: Schemas and config
Read: `DATA.md`, `EVALUATION.md` §1–2.
- [ ] `schemas.py`: pydantic models for every record type. Enums for `event_type`, `qtype`,
  field names, and labels.
- [ ] `config.py`: load YAML into a typed config; `config_hash()` = sha256 of the canonical JSON.

**Done when:** fixture files load into the schemas, and bad records (missing field, wrong
enum) raise errors in tests.

## Phase 2: Event list and memo collection **[HUMAN]**
Read: `DOMAIN.md`, `DATA.md` §1.
- [ ] Claude: write `data/events.csv` with the header only, plus a short checklist
  (`data/COLLECTING.md`) for teammates: which event types and counts are needed, and what
  to record per memo.
- [ ] Humans: find 30–40 events on OCC infomemo search, download PDFs to `data/raw/memos/`,
  and fill in `events.csv`.
- [ ] Claude: `ov check-events` validates the CSV (types, dates, every PDF present, counts per
  type vs. targets) and writes `data/splits.json` (≈8 dev events covering every type; fixed
  seed).

**Done when:** `ov check-events` passes, and `splits.json` exists and is committed.

## Phase 3: Ingest
- [ ] `ingest/pdf_to_text.py`: pdfplumber extraction, header/footer stripping (lines repeated
  on ≥ 50% of pages), and an offset map.
- [ ] `ov ingest` processes all PDFs into `data/text/`. Do the same for distractors.

**Done when:** every memo has a `.txt` and `.offsets.json`; a test round-trips an offset back
to the right text; spot-check 3 memos by eye.

## Phase 4: Gold annotation tooling, then annotation **[HUMAN]**
- [ ] `ov gold-template E007` writes a prefilled annotation JSON (all fields, `value: null`)
  for an annotator.
- [ ] `gold/validate.py`: schema check, plus "evidence is an exact substring of the memo
  text", plus offsets match.
- [ ] `gold/agreement.py`: `ov gold-agreement` compares two annotators per field and lists
  disagreements.
- [ ] `ov gold-merge E007` writes the final file after humans resolve disagreements.
- [ ] Humans: two annotators per event, then reconcile.

**Done when:** every event has a validated `data/gold/{event_id}.json`, and the agreement
report is saved in `results/tables/gold_agreement.csv`.

## Phase 5: Deterministic calculator
Read: `DOMAIN.md` "Derived questions".
- [ ] `calc/contract_calc.py`: `adjusted_strike`, `adjusted_contracts`, `deliverable_shares`,
  `position_shares`. Each reads its rule from the gold record, not from hardcoded split math.
  It returns `UNKNOWN` if the rule is missing.
- [ ] Tests:
  - 2-for-1, 3-for-2, 1-for-10, and special dividend cases.
  - Position-consistency check before and after a pure split.

**Done when:** `test_calc.py` passes and covers every event type.

## Phase 6: Questions
Read: `DATA.md` §4.
- [ ] `questions/templates.py`: templates per (field, qtype), two paraphrases each.
- [ ] `ov make-questions` writes `questions.jsonl` and `answers.jsonl` (separate files),
  about 4–5 per event, at least one of each qtype where possible. Derived gold comes from `calc/`.

**Done when:**
- The question count is 120–200.
- Every qtype is represented.
- No answer value appears in `questions.jsonl`. Add a test for this.

## Phase 7: Contexts
- [ ] `contexts/build.py`: for each question and condition, produce the ordered list of
  `(source_id, text)`.
  - `none`, `correct`, `correct+4` (4 distractors, one of each kind where possible; correct
    memo position balanced over 1–5; fixed seed).
- [ ] `contexts/bm25.py`: BM25 index over all memos; top-5 retrieval; recall@5 helper.

**Done when:** tests confirm the position balance, that `correct+4` always contains the
correct memo exactly once, and that rebuilding with the same seed gives identical output.

## Phase 8: Inference
Read: `EXPERIMENTS.md` "Shared inference setup".
- [ ] Write `scripts/serve_8b.sh` and `scripts/serve_32b.sh` with the vLLM commands.
- [ ] `inference/client.py`: async OpenAI client with the thinking toggle, decoding by mode,
  retry with backoff, and a disk cache keyed by request hash. Capture `content`,
  `reasoning_content`, token counts, and `finish_reason`.
- [ ] `inference/run.py`: expand the config into a request grid, run with a concurrency limit,
  and write `runs/{exp}/{run_id}/raw.jsonl` plus a `config.yaml` copy.
- [ ] Smoke test against the real server: one question, thinking off and on. Confirm
  `reasoning_content` is empty with thinking off and non-empty with it on.

**Done when:**
- The smoke test passes.
- Re-running the same config makes zero new requests (all cache hits).

## Phase 9: Parse and score
Read: `EVALUATION.md` §1–3.
- [ ] `parsing/parse_output.py` with normalization. Tests use messy fixtures: code fences,
  trailing text, "$25.00", "150 shares", "June 10, 2024", "unknown".
- [ ] `scoring/quote_match.py` and `scoring/score.py`. Correctness and support labels are
  separate.
- [ ] `tests/test_no_gold_leak.py`: statically check that `inference/`, `contexts/`, and
  `verify/` don't import `scoring` or reference `gold/` or `answers.jsonl` paths.
- [ ] `ov score --run ...` writes `scored.parquet`.

**Done when:** all label types are covered by fixture tests, and the leak test passes.

## Phase 10: Statistics
- [ ] `analysis/bootstrap.py`: event-clustered bootstrap (B = 10,000) and paired differences.
- [ ] `analysis/metrics.py`: every metric in `EVALUATION.md` §3.
- [ ] Test: on simulated clustered data with a known rate, 95% CIs cover the truth in about
  95% of 200 simulations.

**Done when:** the coverage test passes (within roughly 90–99%).

## Phase 11: E1 pilot on dev, then freeze
- [ ] Run E1 on dev with 8B only, 1 seed. Score it.
- [ ] Read 20 outputs per cell by hand. Fix the prompt, parser, or normalization if labels
  are wrong.
- [ ] Freeze:
  - Tag the git commit `freeze-v1`.
  - Record prompt hashes in `results/FREEZE.md`.
- [ ] After freeze, any change to prompts, parsers, or scoring requires re-running all
  affected test results, and must be noted in `FREEZE.md`.

**Done when:** the dev label audit shows less than 5% scorer mistakes, and `freeze-v1` is tagged.

## Phase 12: E1 full run on test
- [ ] Full grid on test: both models, both thinking modes, 3 evidence levels, 3 seeds.
- [ ] BM25 end-to-end add-on (8B), with retrieval misses vs. generation errors broken out.
- [ ] `ov analyze --exp e1`: tables, main figure, failure cases.

**Done when:** `results/figures/e1_main.pdf` and `results/tables/e1_*.csv` exist, with CIs.

## Phase 13: E2
Read: `EXPERIMENTS.md` E2, `DATA.md` §6.
- [ ] `counterfactual/perturb.py`: consistent edits (all mentions plus dependent terms), and
  `index.jsonl` with `authentic: false`. Test that after an edit no original value remains
  for that field and that dependent terms are updated.
- [ ] Closed-book probe (5 samples) to mark stable priors.
- [ ] Runs: authentic / small / large × thinking × 3 seeds, on 8B.
- [ ] Analysis: adoption vs. magnitude, well-known vs. obscure, thinking.

**Done when:** the E2 figure and tables exist, and the probe stability rate is reported.

## Phase 14: E3
Read: `EXPERIMENTS.md` E3.
- [ ] `verify/quote_check.py` (V1) and `verify/typed_verifier.py` (V2). Test V2's field
  extraction on every dev memo against gold, but gold is only used in the test, never at
  runtime.
- [ ] Calibrate V2 (and V3 if used) thresholds on dev E1 outputs only.
- [ ] Apply them to cached test E1 outputs, then score.
- [ ] Small cross-check: run V2 on E2 counterfactual answers.
- [ ] Risk–coverage curves.

**Done when:** the E3 figure exists, and errors removed / kept / false rejection have CIs.

## Phase 15: E4 (secondary)
- [ ] Three prompt files; run with correct memo, 8B, thinking off and on, 3 seeds.
- [ ] Compare at matched coverage.

**Done when:** the E4 table exists.

## Phase 16: Write-up support
- [ ] `results/SUMMARY.md`: one paragraph and one figure per experiment, the headline
  numbers with CIs, and limitations:
  - decoding changes with thinking mode
  - the familiarity proxy
  - synthetic counterfactuals
  - verifier checks support, not truth
- [ ] Make sure `ov` can reproduce every figure from `runs/`.

## Optional (only after Phase 16)
- [ ] MiniCheck verifier (V3).
- [ ] FaithEval subset (~300 items) through the E1 harness.
- [ ] `ov ask` CLI demo.
