import argparse
import json
from pathlib import Path

from optionverify.agent.llm import OpenAIChatLLM
from optionverify.agent.run import make_toolbox, run_agent
from optionverify.agent.trace import JsonlTracer
from optionverify.config import load_models_config


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the OptionVerify agent one question.")
    ap.add_argument("question")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--trace", type=Path, default=Path("runs/agent/trace.jsonl"))
    args = ap.parse_args()

    models = load_models_config(args.models)
    ep = models.models[args.model]
    llm = OpenAIChatLLM(ep.base_url, ep.name, models.decoding_for(args.think), think=args.think)
    result = run_agent(args.question, llm, make_toolbox(), tracer=JsonlTracer(args.trace, "cli"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
