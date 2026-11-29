"""Go / no-go check before spending GPU time. Run it on the machine that will run `ov run`.

    uv run python scripts/preflight.py                   # data + configs + servers
    uv run python scripts/preflight.py --skip-servers    # data + configs only

Checks, in order: the data files the pipeline needs exist and agree with each other; every
config loads and refers to real model keys and prompt files; each model endpoint answers and
serves the model name the config expects (the name is part of every cache key).
Exit code 0 only if everything passes.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from optionverify.config import check_model_keys, load_experiment_config, load_models_config
from optionverify.schemas import EvidenceLevel

PLACEHOLDER = "GPU_HOST"


def check_data(data: Path) -> list[str]:
    problems = []
    need = ["events.csv", "splits.json", "questions/questions.jsonl", "questions/answers.jsonl",
            "contexts/e1.jsonl", "contexts/e1_meta.jsonl"]  # fmt: skip
    for rel in need:
        if not (data / rel).is_file():
            problems.append(f"missing data/{rel}")
    if problems:
        return problems
    splits = json.loads((data / "splits.json").read_text(encoding="utf-8"))
    questions = [
        json.loads(line)
        for line in (data / "questions/questions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    answers = {
        json.loads(line)["question_id"]
        for line in (data / "questions/answers.jsonl").read_text(encoding="utf-8").splitlines()
    }
    ctx = [
        json.loads(line)
        for line in (data / "contexts/e1.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    n_dev = sum(1 for v in splits.values() if v == "dev")
    print(f"  events {len(splits)} ({n_dev} dev), questions {len(questions)}, contexts {len(ctx)}")
    if not 30 <= len(splits) <= 40:
        problems.append(f"{len(splits)} events (expected 30-40)")
    if not 120 <= len(questions) <= 200:
        problems.append(f"{len(questions)} questions (expected 120-200)")
    if {q["question_id"] for q in questions} != answers:
        problems.append("questions.jsonl and answers.jsonl disagree on question ids")
    if any(q["event_id"] not in splits for q in questions):
        problems.append("a question belongs to an event with no split")
    have = {(r["question_id"], r["condition"]) for r in ctx}
    for q in questions:
        for level in EvidenceLevel:
            if level == EvidenceLevel.BM25:  # retrieved at run time, not stored
                continue
            if (q["question_id"], level.value) not in have:
                problems.append(f"no {level.value} context for {q['question_id']}")
                break
    return problems


def check_configs(configs: Path, root: Path) -> tuple[list[str], dict]:
    problems = []
    models = load_models_config(configs / "models.yaml")
    for path in sorted(configs.glob("e*.yaml")):
        try:
            cfg = load_experiment_config(path)
            check_model_keys(cfg, models)
        except Exception as exc:  # noqa: BLE001 - report every bad config
            problems.append(f"{path.name}: {exc}")
            continue
        for attr in ("prompt_system", "prompt_user", "closed_book_system"):
            rel = getattr(cfg, attr, None)
            if rel and not (root / rel).is_file():
                problems.append(f"{path.name}: {attr} file {rel} not found")
        print(f"  {path.name}: ok")
    return problems, models


def check_servers(models, used: set[str]) -> list[str]:
    problems = []
    for key in sorted(used):
        ep = models.models[key]
        if PLACEHOLDER in ep.base_url:
            problems.append(f"{key}: base_url still has the {PLACEHOLDER} placeholder")
            continue
        try:
            with urllib.request.urlopen(ep.base_url.rstrip("/") + "/models", timeout=10) as resp:
                served = [m["id"] for m in json.load(resp)["data"]]
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            problems.append(f"{key}: cannot reach {ep.base_url} ({exc})")
            continue
        if ep.name not in served:
            problems.append(f"{key}: server serves {served}, config expects {ep.name!r}")
        else:
            print(f"  {key}: {ep.base_url} serves {ep.name}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--skip-servers", action="store_true")
    ap.add_argument("--models-used", default="qwen3-8b", help="comma-separated model keys to ping")
    args = ap.parse_args(argv)
    root = args.root
    problems: list[str] = []
    print("data:")
    problems += check_data(root / "data")
    print("configs:")
    cfg_problems, models = check_configs(root / "configs", root)
    problems += cfg_problems
    if not args.skip_servers:
        print("servers:")
        problems += check_servers(models, set(args.models_used.split(",")))
    if problems:
        print("\nNOT READY:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nREADY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
