"""Does Qwen3-8B tool calling work through vLLM? (agent extension go/no-go)

    uv run python scripts/check_tool_calling.py --model qwen3-8b --trials 10

Server must be started with --enable-auto-tool-choice --tool-call-parser hermes
(scripts/serve_8b.sh does this). Offers a strike calculator tool, asks tool-worthy questions,
and reports how often the model emits a valid call with the right arguments.
"""

import argparse
import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI

from optionverify.config import load_models_config

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "adjusted_strike",
            "description": "Compute the adjusted strike for a split or dividend rule.",
            "parameters": {
                "type": "object",
                "properties": {
                    "strike": {"type": "number"},
                    "rule": {"type": "string", "description": "e.g. 'divide by 2'"},
                },
                "required": ["strike", "rule"],
            },
        },
    }
]
CASES = [(150, "divide by 2"), (90, "divide by 3"), (60, "divide by 1.5"), (120, "reduce by 5")]


async def main(model_key: str, models_path: Path, trials: int, think: bool) -> None:
    models = load_models_config(models_path)
    ep = models.models[model_key]
    api = AsyncOpenAI(base_url=ep.base_url, api_key="EMPTY")
    valid = correct = 0
    for i in range(trials):
        strike, rule = CASES[i % len(CASES)]
        r = await api.chat.completions.create(
            model=ep.name,
            messages=[
                {
                    "role": "user",
                    "content": f"The memo says: strikes are adjusted by the rule '{rule}'. "
                    f"Use the tool to get the adjusted strike for a ${strike} strike.",
                }
            ],
            tools=TOOLS,
            temperature=0.6,
            extra_body={"chat_template_kwargs": {"enable_thinking": think}},
        )
        calls = r.choices[0].message.tool_calls or []
        try:
            args = json.loads(calls[0].function.arguments)
            valid += calls[0].function.name == "adjusted_strike"
            correct += args.get("strike") == strike and args.get("rule") == rule
        except (IndexError, json.JSONDecodeError):
            pass
    print(f"think={think}: valid tool call {valid}/{trials}, correct arguments {correct}/{trials}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    ap.add_argument("--trials", type=int, default=8)
    args = ap.parse_args()
    for think in (False, True):
        asyncio.run(main(args.model, args.models, args.trials, think))
