#!/usr/bin/env bash
# Serve Qwen3-32B (about 64 GB of bf16 weights). Needs 2 GPUs, or a quantized checkpoint
# (e.g. Qwen/Qwen3-32B-AWQ, then edit configs/models.yaml `name`) on one.
set -euo pipefail
exec vllm serve Qwen/Qwen3-32B --port 8001 --max-model-len 32768 \
  --tensor-parallel-size "${TP:-2}" --reasoning-parser qwen3
