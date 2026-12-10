# Runbook: from a GPU to E1 / E3 results

Everything below the "Server" step has been rehearsed end to end against a fake vLLM server
(`uv run pytest tests/test_end_to_end.py`), over real HTTP, on the real data. What the rehearsal
cannot tell you is how a real model scores. Run all commands from the repo root.

## 0. Once per machine

```bash
git pull
uv sync --extra agent          # core deps + LangGraph (agent only); plain `uv sync` skips it
uv run pytest -q               # expect everything green before touching a GPU
```

## 1. Server (on the GPU machine)

vLLM needs compute capability >= 7.0 (A100 / H100 are fine; a GTX 1080 Ti is not).

```bash
scripts/serve_8b.sh                            # Qwen3-8B on :8000, bf16 on 24 GB+
MODEL=Qwen/Qwen3-8B-AWQ scripts/serve_8b.sh    # only if the GPU has < ~20 GB free
TP=2 scripts/serve_32b.sh                      # Qwen3-32B on :8001, 2 GPUs (or 1x80 GB, tight)
```

Edit `configs/models.yaml`: replace `GPU_HOST` in each `base_url`, and make `name:` equal the
checkpoint you actually serve (`name` is part of every cache key, so a quantized run can never
be mistaken for a bf16 one). If 32B is not available, delete `qwen3-32b` from
`models:` in `configs/e1.yaml` and say so in the write-up.

## 2. Go / no-go

```bash
uv run python scripts/preflight.py --models-used qwen3-8b          # add ,qwen3-32b if used
uv run python scripts/smoke_test.py --model qwen3-8b               # PASS = reasoning empty off, non-empty on
uv run python scripts/check_tool_calling.py --model qwen3-8b --trials 10   # agent go/no-go
```

Stop here if any of these fail. Paste the output to whoever is debugging.

## 3. E1 pilot on dev (8B, 1 seed), then score

Make a one-seed copy of the config so the pilot does not use the full grid:

```bash
sed 's/seeds: \[0, 1, 2\]/seeds: [0]/; s/models: \[qwen3-8b, qwen3-32b\]/models: [qwen3-8b]/' \
  configs/e1.yaml > configs/e1_pilot.yaml
uv run ov run --config configs/e1_pilot.yaml --split dev --limit 5     # 5 questions: sanity
uv run ov run --config configs/e1_pilot.yaml --split dev               # full dev pilot
uv run ov score --run runs/e1/<run_id>                                 # -> scored.parquet
```

Then read about 20 outputs per cell by hand (`raw.jsonl`, `scored.parquet`) and fix the prompt,
parser or normalization if the labels are wrong. Target: < 5% scorer mistakes. **Tune on dev
only.** Reruns are free: finished requests come from the disk cache (`runs/cache/`).

## 4. Freeze, then the full E1 run on test

```bash
git tag -a freeze-v1 -m "freeze after dev pilot" && git push origin freeze-v1
# prompts, parser, scorer, verifier rules and decoding are now frozen. `ov run --split test`
# refuses to start unless this tag exists and those files are unchanged since it.
# (-a/-m: needed when your git config signs tags; a bare `git tag` then fails.)
uv run ov run --config configs/e1.yaml --split test
uv run ov score --run runs/e1/<run_id>
```

Up to ~5,800 requests for the full grid (3 seeds, 2 models); thinking-mode requests are long.
The run is resumable: if it dies, rerun the same command.

## 5. E3 (no GPU needed)

```bash
uv run ov verify --run runs/e1/<run_id>             # V0/V1/V2 verdicts -> verdicts.parquet
uv run ov e3-report --run runs/e1/<run_id>          # results/tables/e3_*.csv + e3_risk_coverage figure + failures/e3.md
```

## 5a. V3 MiniCheck (optional E3 checker; GPU helps, CPU works)

```bash
uv sync --extra v3                                         # torch + transformers
uv run ov v3-score --run runs/e1/<E1 dev run_id>           # self-check, then v3_scores.parquet
uv run ov v3-calibrate --run runs/e1/<E1 dev run_id>       # results/v3_threshold.json (dev only)
uv run ov v3-score --run runs/e1/<E1 test run_id>
uv run ov v3-report --run runs/e1/<E1 test run_id>         # results/tables/e3_v3_*.csv + figure
```

Re-checks the saved E1 answers (correct, correct+4); nothing is regenerated. Claim = question +
answer, document = the cited memo, `lytang/MiniCheck-RoBERTa-Large`. The threshold maximizes
errors removed minus false rejections on dev (rule fixed in `analysis/v3_report.py`), and
`v3-report` refuses a threshold that was not calibrated on a dev run. `ov verify` and `ov score`
must already have run on the test run (they have, for E3).

## 5b. E2: memo vs. memory (GPU server)

```bash
uv run ov run --config configs/e2.yaml --split dev        # dev trial, 8B
uv run ov run --config configs/e2.yaml --split test       # 8B (needs the freeze, like E1)
uv run ov run --config configs/e2_32b.yaml --split test   # 32B
uv run ov run --config configs/e2_both.yaml --split test  # combined run, all from cache
uv run ov e2-report --run runs/e2/<run_id>                # labels, tables, figure, cases, V1/V2 cross-check
```

## 5b'. E1 BM25 end-to-end add-on (GPU server, 8B)

```bash
uv run ov run --config configs/e1_bm25.yaml --split dev     # 228 requests (38 q x 2 thinking x 3 seeds)
uv run ov run --config configs/e1_bm25.yaml --split test    # 822 requests
uv run ov score --run runs/e1/<bm25_run_id>
uv run ov bm25-report --run runs/e1/<bm25_run_id> --oracle runs/e1/<E1 test run_id>
```

Top-5 BM25 over every memo (authentic + distractors), query = question text. Writes
`results/tables/e1_bm25_{summary,errors,vs_oracle}.csv`: recall@5, errors split into retrieval
misses (memo not retrieved) and generation errors (memo retrieved, answer wrong), and bm25 minus
the hand-given correct memo. Recall@5 is 100% on dev and 95.6% on test (retrieval only, no model).

## 5c. E4: prompt wording (GPU server, 8B)

```bash
uv run ov run --config configs/e4.yaml --split dev --limit 5   # tiny first: 90 requests
uv run ov run --config configs/e4.yaml --split dev             # dev trial: 38 questions x 3 prompts x 2 thinking x 3 seeds
uv run ov score --run runs/e4/<run_id>
uv run ov analyze --exp e4 --run runs/e4/<run_id>              # results/tables/e4_*.csv, figures/e4_main.*, failures/e4.md
uv run ov run --config configs/e4.yaml --split test            # needs the freeze, like E1
```

Every prompt gets the same correct memo (the E1 `correct` documents); only the system prompt
differs. A prompt pair counts as compared at matched coverage only when the whole 95% CI of the
coverage difference lies within +/-5 points (`MATCH_MARGIN` in `analysis/e4_report.py`); the
`verdict` column of `e4_paired.csv` says so. Lower risk at lower coverage is not a win.

## 5d. FaithEval subset (optional; GPU server, 8B)

```bash
uv run ov faitheval-fetch                                   # data/faitheval/ (needs internet; ~20 s)
uv run ov run --config configs/faitheval.yaml --split test  # 600 requests (300 items x 2 thinking)
uv run ov score --run runs/faitheval/<run_id>
uv run ov analyze --exp faitheval --run runs/faitheval/<run_id>   # results/tables/faitheval_*.csv
```

150 counterfactual (multiple choice; the context argues for an answer that contradicts common
knowledge) + 150 unanswerable items, sampled with seed 0, through the E1 prompts. The answer key
goes to `data/faitheval/answers.jsonl`, which only `faitheval/score.py` reads. Not committed:
the datasets declare no license. `meta.json` pins the dataset revisions.

## 5e. Demo and reproduction

```bash
uv run ov ask "How many shares does each adjusted ROL contract deliver after the 2015 split?"
bash scripts/reproduce_results.sh    # rebuild every committed table/figure from runs/, then git diff results/
```

`ov ask` = BM25 top-5 -> answer (E1 prompt) -> V2 check -> answer with citation, or UNKNOWN if V2
withholds it. `reproduce_results.sh` takes run ids from env vars (`E1_RUN`, `E2_RUN`, `E4_RUN`,
`BM25_RUN`, `FAITHEVAL_RUN`, `V3=1`) and skips any run that is not there.

## 5f. MCP server (optional demo; no GPU)

```bash
uv sync --extra mcp       # add --extra agent / --extra v3 too if you use those (uv sync keeps only listed extras)
claude mcp add optionverify -- uv run --directory /path/to/option-verify ov mcp-serve
```

Exposes to any MCP client (Claude Code, Claude Desktop), all read-only and reusing the
experiment code; not part of any experiment:
- `list_memos`, `search_memos`, `read_memo`: the memo corpus
- `memo_terms(memo_id)`: every contract term V2's extractor reads from a memo (UNKNOWN when not
  stated or stated two ways); the starting point for summaries
- `adjust_position(memo_id, contracts, strike)`: new contracts, strike and shares with the ratio,
  strike rule and deliverable read from the memo by V2's extractor, never supplied by the model;
  UNKNOWN with a note when the memo does not state a term cleanly
- `check_answer(term, answer, source_id, quote?)`: V2 on one named term; V1 only with a quote
- `adjusted_strike(strike, divisor | reduction)`, `adjusted_contracts`, `position_shares`: the bare
  calculator

v1.1 came from a live session: the model fed the calculator a contract ratio of 1 for NVDA's
10-for-1 split (memo: 10), and `check_answer` misfired because it guessed the term from the
question. `adjust_position` and the named `term` remove both failure modes. v1.2 adds
`memo_terms`: in the second session the model summarized the AMZN memo by reading it and said
the contract count does not change (memo: contract multiplier 20).

## 6. Agent extension (optional)

Needs `uv sync --extra agent` and the server started by `scripts/serve_8b.sh` (tool-call flags).
The agent runs once with no checker (`--verifier v0`); V1 and V2 are then applied to the same
answers (`agent-verify`), as E3 does for single-pass answers. The baseline is the BM25 single-pass
run (5b'): same retriever, same model, no tools.

```bash
uv run python scripts/check_tool_calling.py --model qwen3-8b --trials 10   # go/no-go
uv run ov run-agent --split dev --seeds 0 --verifier v0 --limit 20         # tiny first
uv run ov run-agent --split dev --seeds 0 --verifier v0                    # dev check: read a few traces
uv run ov run-agent --split test --seeds 0,1,2 --verifier v0               # ~137 x 3 questions, a few calls each
uv run ov agent-verify --run runs/agent/<run_id>                            # V0/V1/V2 verdicts, no requests
# then the same four steps with --think added (dev first; test only if dev looks sane), and
# --baseline-think instead of --no-baseline-think in agent-report
uv run ov score --run runs/agent/<run_id>
uv run ov agent-report --agent runs/agent/<run_id> --baseline runs/e1/<bm25_test_run_id> \
    --baseline-condition bm25 --baseline-model qwen3-8b --no-baseline-think
```

Writes `results/tables/agent_*.csv` (tool use, status mix, operating points for agent+v0/v1/v2
and single pass, paired differences with the E4 matched-coverage rule, what each checker
withheld) and `results/failures/agent.md`. The trace of every node is in
`runs/agent/<run_id>/trace.jsonl`.

## 7. What is NOT runnable yet

| Piece | State |
|---|---|

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `preflight`: server serves X, config expects Y | `name:` in `configs/models.yaml` differs from the served checkpoint |
| `ov run` rows all have `error` | server down / wrong port; fix and rerun (errors are retried, successes are cached) |
| many `truncated` in thinking mode | hit `max_tokens` (8192); report it, do not raise the limit mid-experiment |
| `refusing to run split=test` | no `freeze-v1` tag yet, or a frozen file changed since it (the message lists which). Only `base_url` in `configs/models.yaml` may change after the freeze. |
| `reasoning_content` empty with thinking on | vLLM started without `--reasoning-parser qwen3` (older vLLM: `deepseek_r1`) |
| `ov run-agent` tool calls missing | server not started with `--enable-auto-tool-choice --tool-call-parser hermes` |
| `Disk quota exceeded` | `pip cache purge`; keep model files out of $HOME |
