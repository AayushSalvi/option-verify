"""Smoke test against a running vLLM server (roadmap Phase 8).

    uv run python scripts/smoke_test.py --model qwen3-8b

Sends one question with thinking off and on, and checks that reasoning_content is empty
with thinking off and non-empty with it on. Run it on the GPU server (or with the port
forwarded). Bypasses the cache so it always hits the server.
"""

import argparse
import asyncio
import sys
from pathlib import Path

from optionverify.config import load_models_config
from optionverify.inference.client import DiskCache, Request, VLLMClient

MESSAGES = [
    {"role": "system", "content": 'Reply with a single JSON object: {"answer": <value>}.'},
    {
        "role": "user",
        "content": "A 2-for-1 stock split doubles the share count. "
        "What is the new strike for a $100 strike?",
    },
]


async def main(model_key: str, models_path: Path) -> int:
    models = load_models_config(models_path)
    endpoint = models.models[model_key]
    import tempfile

    cache = DiskCache(Path(tempfile.mkdtemp()) / "smoke.jsonl")
    client = VLLMClient(endpoint.base_url, cache)
    ok = True
    for think in (False, True):
        req = Request(endpoint.name, MESSAGES, think, 0, models.decoding_for(think))
        resp, _ = await client.complete(req)
        has_reasoning = bool(resp.reasoning_content)
        passed = has_reasoning == think
        ok &= passed
        reasoning = "yes" if has_reasoning else "no"
        print(
            f"think={think}: finish={resp.finish_reason} reasoning={reasoning}"
            f" tokens={resp.completion_tokens} content={resp.content!r:.80} -> "
            f"{'PASS' if passed else 'FAIL'}"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    args = ap.parse_args()
    sys.exit(asyncio.run(main(args.model, args.models)))
