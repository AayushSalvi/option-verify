#!/usr/bin/env bash
# Phase 16: rebuild every committed table and figure from the saved runs (no GPU, no requests).
#
#   bash scripts/reproduce_results.sh            # then: git status results/ ; git diff --stat results/
#
# Run ids default to the ones in results/SUMMARY.md section 9; override any of them with an env
# var. Steps whose run folder does not exist are skipped with a note (e.g. E4/BM25/V3/FaithEval
# before they have been run). Every CSV should come back byte-identical (fixed bootstrap seeds);
# PDFs can differ only in embedded metadata, so compare figures by eye.
set -euo pipefail
cd "$(dirname "$0")/.."

E1_RUN=${E1_RUN:-runs/e1/e1-test-4bf32ff5a5}
E2_RUN=${E2_RUN:-runs/e2/e2-test-0ca53f8703}
E4_RUN=${E4_RUN:-}                  # runs/e4/e4-test-...
BM25_RUN=${BM25_RUN:-}              # runs/e1/e1-test-... (configs/e1_bm25.yaml)
FAITHEVAL_RUN=${FAITHEVAL_RUN:-}    # runs/faitheval/faitheval-test-...
AGENT_RUN=${AGENT_RUN:-}            # runs/agent/agent-test-... (a --verifier v0 run)
V3=${V3:-0}                         # 1 once results/v3_threshold.json and v3_scores exist

step() { echo; echo "== $*"; }
have() { [[ -n "$1" && -d "$1" ]] || { echo "   skipped: run folder '${1:-<unset>}' not found"; return 1; }; }

step "E1 tables (incl. by event type), figure, failure cases"
have "$E1_RUN" && uv run ov analyze --exp e1 --run "$E1_RUN"

step "E3 tables (incl. by event type), risk-coverage curve and figure, failure cases"
have "$E1_RUN" && uv run ov e3-report --run "$E1_RUN"

step "E2 tables, figure, failure cases, verifier cross-check"
have "$E2_RUN" && uv run ov e2-report --run "$E2_RUN"

step "E4 prompt wording"
have "$E4_RUN" && uv run ov analyze --exp e4 --run "$E4_RUN"

step "E1 BM25 add-on"
have "$BM25_RUN" && uv run ov bm25-report --run "$BM25_RUN" --oracle "$E1_RUN"

step "V3 MiniCheck (optional)"
if [[ "$V3" == 1 ]]; then uv run ov v3-report --run "$E1_RUN"; else echo "   skipped: V3=0"; fi

step "Agent vs. single pass (BM25 baseline)"
have "$AGENT_RUN" && have "$BM25_RUN" && uv run ov agent-report --agent "$AGENT_RUN" \
  --baseline "$BM25_RUN" --baseline-condition bm25 --baseline-model qwen3-8b --no-baseline-think

step "FaithEval (optional)"
have "$FAITHEVAL_RUN" && uv run ov analyze --exp faitheval --run "$FAITHEVAL_RUN"

echo
git status --short results/
