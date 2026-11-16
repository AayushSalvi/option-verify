#!/usr/bin/env bash
# Serve Qwen3-8B for OptionVerify. One GPU.
#
#   16 GB GPU:  MODEL=Qwen/Qwen3-8B-AWQ scripts/serve_8b.sh     (bf16 weights alone are ~16 GB)
#   24 GB+ GPU: scripts/serve_8b.sh                              (full bf16)
#
# configs/models.yaml `name` MUST equal MODEL: it is part of every cache key, so a quantized
# run can never be mistaken for a bf16 one.
# MAX_LEN 16384 covers the longest prompt (~8k tokens) plus 8192 thinking tokens.
# --enable-auto-tool-choice / --tool-call-parser are only for the agent extension; they do
# not change normal chat completions. Older vLLM: use `--reasoning-parser deepseek_r1`.
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3-8B}"
exec vllm serve "$MODEL" --port 8000 \
  --max-model-len "${MAX_LEN:-16384}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --max-num-seqs "${MAX_SEQS:-16}" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser hermes
