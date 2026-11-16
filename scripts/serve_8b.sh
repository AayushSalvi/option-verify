#!/usr/bin/env bash
# Serve Qwen3-8B for OptionVerify. Run on the GPU server; one GPU is enough.
# --enable-auto-tool-choice / --tool-call-parser are only needed for the agent extension;
# they do not change normal chat completions.
# Older vLLM versions: use `--reasoning-parser deepseek_r1`.
set -euo pipefail
exec vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 32768 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser hermes
