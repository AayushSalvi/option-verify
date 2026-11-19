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
uv run ov e3-report --run runs/e1/<run_id>          # results/tables/e3_*.csv
```

## 6. Agent extension (optional)

```bash
uv run ov run-agent --split dev --model qwen3-8b --seeds 0 --limit 20   # tiny first
uv run ov run-agent --split dev --model qwen3-8b --seeds 0
uv run ov score --run runs/agent/<run_id>
uv run ov agent-report --agent runs/agent/<run_id> --baseline runs/e1/<e1_run_id> \
    --baseline-condition correct+4
```

## 7. E2: memo vs. memory (needs the GPU server; the code is tested without one)

```bash
uv run ov run --config configs/e2.yaml --split dev       # 230 requests: 10 pairs, authentic/small/large + probe
uv run ov score --run runs/e2/<run_id>                   # scored.parquet (trials) + probe.parquet (priors)
uv run ov analyze --exp e2 --run runs/e2/<run_id>        # results/tables/e2_*.csv, results/figures/e2_main.*
uv run ov run --config configs/e2.yaml --split test      # 690 requests (needs the freeze, like E1)
```

Per (event, field) pair, authentic / small / large get the same question and the same prompt, with
the memo under the original memo's id. The probe asks the question closed-book five times. A stable
prior is the same answer in 4 of 5. Read the output as: adoption (every edited trial) and prior
retention (only pairs with a stable prior). "Stable prior" is observable answer agreement, not
internal memory. The code lives in `src/optionverify/e2/`, outside the frozen directories, so
adding or changing it never trips the freeze check. `tests/test_e2.py` drives all of this against
stand-in models with fixed behavior. Not yet done: the V2 cross-check on E2 answers (E3).

## 8. What is NOT runnable yet

| Piece | State |
|---|---|
| E4 prompts | `ov run` runs E1 and E2 only. The three prompt files exist; the grid and report do not. |
| `ov analyze` for E3/E4 | E1 and E2 have figures. E3 has tables only (`e3-report`); the risk-coverage figure needs `verdicts.parquet` from the run on the GPU box. |
| BM25 end-to-end add-on | The index exists (`contexts/bm25.py`); the run and the retrieval-miss vs. generation-error split do not. |
| V3 MiniCheck | Optional, not started. |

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
