# Freeze record: `freeze-v1`

Tagged 2026-11-18, after the Phase 11 dev pilot. From here on, `ov run --split test` checks
that nothing below has changed since the tag (`src/optionverify/freeze.py`). Any later change to
these files means re-running every affected test result, and must be noted at the bottom.

## Dev pilot that this freeze rests on

- Run `e1-dev-bf0b8b2103`: Qwen3-8B, dev split (8 events, 38 questions), evidence
  {none, correct, correct+4} x thinking {off, on}, seed 0: 228 answers, 0 request errors,
  1 truncated (thinking, closed-book).
- Label audit, first pass: about 21 of the 152 with-memo answers were mislabeled because of
  question wording or answer normalization, not the model ("contract multiplier" clashing
  with the memo's contract-count line; an effective date asked for unadjusted dividends; rule,
  no-change and number-in-sentence wordings the parser missed). Fixed in `85be851`.
- Second pass, on all 228 answers after the fixes: no scorer mistakes found (target < 5%).
  Borderline, kept as written: for ordinary dividends the model sometimes answers UNKNOWN to
  "how many contracts does each original become" (memo: "will not be adjusted", gold 1). Those
  are scored as over-abstention.

## Serving setup (ds8)

- vLLM 0.11.0, transformers 4.57.6, `--reasoning-parser qwen3`, `--max-model-len 32768`,
  NVIDIA A100 80GB PCIe.
- `Qwen/Qwen3-8B`, snapshot `b968826d9c46dd6066d109eabc6255188de91218`.
- Decoding as in `configs/models.yaml` (think off: T 0.7, top-p 0.8, top-k 20, 1024 tokens;
  think on: T 0.6, top-p 0.95, top-k 20, 8192 tokens).
- E1 runs as `configs/e1_8b.yaml` then `configs/e1_32b.yaml` (each is `e1.yaml` with one
  model; the response cache is shared, so `ov run --config configs/e1.yaml --split test`
  afterwards rebuilds the combined run from cache with zero new requests).

## Frozen files (sha256, first 16 hex, LF line endings)

| File | sha256 |
|---|---|
| `prompts/agent_system.txt` | `bdc9c53ff967a223` |
| `prompts/answer_system.txt` | `b54f34300f2c3b27` |
| `prompts/answer_user.j2` | `d0d4192d2b935b95` |
| `prompts/closed_book_system.txt` | `1dc84d4b3f437cfe` |
| `prompts/e4_cautious.txt` | `d0d2baa0597146d3` |
| `prompts/e4_direct.txt` | `40cbebb570008227` |
| `prompts/e4_quote_first.txt` | `df261e1c3c8403a3` |
| `configs/e1.yaml` | `519b752e2a63df2d` |
| `configs/e2.yaml` | `05837f3faafc124f` |
| `configs/e3.yaml` | `defb0ae67bbcdd77` |
| `configs/e4.yaml` | `51757b68e5920237` |
| `src/optionverify/parsing/__init__.py` | `c55edc1dc257ffd8` |
| `src/optionverify/parsing/parse_output.py` | `0aa6a0433bf860b6` |
| `src/optionverify/scoring/__init__.py` | `821e31d1aeed3929` |
| `src/optionverify/scoring/quote_match.py` | `42fd8761c7b1ef3d` |
| `src/optionverify/scoring/score.py` | `fbd7341c19e87903` |
| `src/optionverify/scoring/verified.py` | `ff506d65defa52ed` |
| `src/optionverify/verify/__init__.py` | `36431b476003284d` |
| `src/optionverify/verify/minicheck.py` | `b49979390b47deec` |
| `src/optionverify/verify/quote_check.py` | `7dc684cb75b12e8b` |
| `src/optionverify/verify/run.py` | `fa376dbc71de6c14` |
| `src/optionverify/verify/typed_verifier.py` | `a4416eb1c36bab5b` |
| `src/optionverify/calc/__init__.py` | `0db340076ed0c8dc` |
| `src/optionverify/calc/contract_calc.py` | `81487b90ea44aeaa` |
| `src/optionverify/questions/__init__.py` | `b61690746217fdc0` |
| `src/optionverify/questions/generate.py` | `99ae1bb6bdaf16cc` |
| `src/optionverify/questions/templates.py` | `414062135d45d7d5` |
| `src/optionverify/textmatch.py` | `51896ecf5fb7e11b` |
| `src/optionverify/memo_fields.py` | `8f92b08b7a4853ea` |
| `data/questions/answers.jsonl` | `fd0a08950c82e3b6` |
| `data/questions/questions.jsonl` | `cf319174384de175` |
| `data/contexts/e1.jsonl` | `3385ef7f809cf292` |
| `data/contexts/e1_meta.jsonl` | `acfa2e6640aa6088` |
| `data/splits.json` | `42d1f5f6c58da3dc` |

## Changes after the freeze

No frozen file has changed. Added after the tag, outside the frozen paths:

- 2026-11-20: E2 wiring and analysis. `inference/run.py` builds the E2 grid (authentic and
  altered memo under the same source id and prompt, plus the closed-book probe);
  `analysis/e2_report.py` labels answers (`context_adopted`, `prior_retained`, `abstain`,
  `other`) exactly as EXPERIMENTS.md E2 defines them. The labels were written before any E2
  output existed, then piloted on the 4 dev E2 events before the test run.
- 2026-11-20: E3 risk-coverage curve (`analysis/e3_report.py`): V1 re-run on cached E1
  answers at several quote-match thresholds. The operating threshold stays 90 (configs/e3.yaml).
- 2026-11-21: E2 extended to Qwen3-32B with `configs/e2_32b.yaml` (a copy of the frozen
  `configs/e2.yaml` with the model changed; same prompts, parser and labels), after its own dev
  trial; `configs/e2_both.yaml` rebuilds the combined run from the cache. E2 report handles
  several models; E3 report adds a per-model table. No frozen file changed.
- 2026-11-28: E4 wiring and analysis, before any E4 output existed. `inference/run.py` builds the
  E4 grid from the frozen `configs/e4.yaml` and prompt files, with the E1 `correct` documents
  (frozen `data/contexts/e1.jsonl`); rows carry `context_source_ids` so the frozen scorer
  rebuilds the documents. `analysis/e4_report.py` (`ov analyze --exp e4`) fixes the
  matched-coverage rule up front: the coverage-difference CI must lie within +/-5 points.
  No frozen file changed.
- 2026-11-28: E1 BM25 end-to-end add-on. New evidence level `bm25` in `schemas.py` and
  `configs/e1_bm25.yaml` (the frozen `configs/e1.yaml` with 8B only and `evidence: [bm25]`;
  same prompts and decoding). `inference/run.py` retrieves the top 5 over all memos from the
  question text; rows carry `context_source_ids` for the frozen scorer. `analysis/bm25_report.py`
  (`ov bm25-report`). E1 grid, contexts and run ids are unchanged. No frozen file changed.
- 2026-11-28: V3 MiniCheck (optional E3 checker), before any MiniCheck score existed. Lives in
  `src/optionverify/v3/` because `verify/` (with its `minicheck.py` stub) is frozen; added to the
  gold-leak test. `configs/e3.yaml` is unchanged: V3 is applied by `ov v3-report` on top of the
  V0-V2 verdicts. Threshold rule fixed up front: maximize errors removed minus false rejections
  on dev, ties to 0.5. New optional extra `v3` (torch, transformers). No frozen file changed.
- 2026-11-28: FaithEval subset (optional extra): `configs/faitheval.yaml` (E1 prompts and
  decoding, 8B), `FaithEvalConfig`, grid in `inference/run.py` (reads only the items file),
  `faitheval/` (fetch, score, tables), `ov faitheval-fetch`, and `ov score` / `ov analyze`
  dispatch. The frozen parser is reused with no field. No frozen file changed.
- 2026-11-28: Per-event-type breakdowns (`analysis/breakdowns.py`): `ov analyze --exp e1` also
  writes `e1_by_event_type.csv`, `ov e3-report` writes `e3_by_event_type.csv` and
  `results/failures/e3.md`. Existing tables are computed exactly as before. No frozen file changed.
- 2026-11-28: Agent extension, before any agent run: the graph's checker is now a choice
  (`--verifier v0|v1|v2`, default v1 as before, same run ids); `agent/verify.py` +
  `ov agent-verify` apply V0/V1/V2 afterwards to a v0 run; `agent-report` compares agent+v0/v1/v2
  with single pass under the E4 matched-coverage rule and writes `results/failures/agent.md`.
  The frozen `prompts/agent_system.txt` is unchanged. No frozen file changed.
- 2026-11-28: MCP server (`mcpserver/`, `ov mcp-serve`, optional extra `mcp`): read-only tools
  over the corpus, calculator and checkers; in the gold-leak test. Not part of any experiment.
  No frozen file changed.
- 2026-11-28: `ov ask` demo (`ask.py`) and `scripts/reproduce_results.sh` (Phase 16). Neither
  changes how any result is produced. No frozen file changed.
