"""Run the agent over a split and write an E1-shaped raw.jsonl.

    uv run ov run-agent --split dev --model qwen3-8b --seeds 0

Rows match inference/run.py (`condition` is "agent") plus the agent's own fields, so
`ov score --run runs/agent/<run_id>` and the same metrics, bootstrap and risk-coverage code apply.
Resumable: finished (question, seed) pairs are skipped on rerun; failed ones are retried. A
question that crashes the run is kept as an error row, never dropped.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from optionverify.agent.llm import ChatLLM
from optionverify.agent.run import VERIFIERS, run_agent
from optionverify.agent.tools import ToolBox
from optionverify.agent.trace import JsonlTracer, Tracer, null_tracer
from optionverify.config import config_hash
from optionverify.schemas import Question

CONDITION = "agent"


def run_id_for(model_key: str, think: bool, seeds: list[int], split: str, limit: int | None,
               prompt: str, verifier: str = "v1") -> str:  # fmt: skip
    basis = {"model": model_key, "think": think, "seeds": seeds, "split": split,
             "limit": limit, "prompt": prompt}  # fmt: skip
    if verifier != "v1":  # v1 was the only checker before; its run ids stay the same
        basis["verifier"] = verifier
    return f"agent-{split}-{config_hash(basis)[:10]}"


def _row(
    run_id: str, q: Question, model_key: str, think: bool, seed: int, verifier: str
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "question_id": q.question_id,
        "event_id": q.event_id,
        "condition": CONDITION,
        "model": model_key,
        "think": think,
        "seed": seed,
        "agent_verifier": verifier,
    }


def run_agent_eval(
    questions: list[Question],
    llm_factory: Callable[[int], ChatLLM],
    toolbox: ToolBox,
    *,
    model_key: str,
    think: bool,
    seeds: list[int],
    split: str,
    runs_dir: Path = Path("runs"),
    system_prompt: str,
    root: Path = Path("."),
    limit: int | None = None,
    concurrency: int = 4,
    trace: bool = True,
    verifier: str = "v1",
) -> dict[str, Any]:
    if verifier not in VERIFIERS:
        raise ValueError(f"unknown verifier {verifier!r}; choose from {sorted(VERIFIERS)}")
    chosen = sorted(questions, key=lambda q: q.question_id)[:limit]
    run_id = run_id_for(model_key, think, seeds, split, limit, system_prompt, verifier)
    out = runs_dir / "agent" / run_id
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.jsonl"

    done: dict[tuple[str, int], dict[str, Any]] = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    done[(r["question_id"], r["seed"])] = r

    tracer: Tracer = JsonlTracer(out / "trace.jsonl", run_id) if trace else null_tracer
    lock = threading.Lock()
    todo = [(q, seed) for q in chosen for seed in seeds if (q.question_id, seed) not in done]

    def work(item: tuple[Question, int]) -> None:
        q, seed = item
        row = _row(run_id, q, model_key, think, seed, verifier)
        try:
            result = run_agent(
                q.text, llm_factory(seed), toolbox, system_prompt=system_prompt,
                verifier=VERIFIERS[verifier], tracer=tracer, root=root,
            )  # fmt: skip
            row |= {**result, "finish_reason": "stop", "error": None}
        except Exception as exc:  # noqa: BLE001 - recorded, never dropped
            row |= {"error": f"{type(exc).__name__}: {exc}", "content": None}
        with lock:
            done[(q.question_id, seed)] = row
            with raw_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        list(pool.map(work, todo))

    rows = [done[(q.question_id, s)] for q in chosen for s in seeds if (q.question_id, s) in done]
    raw_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    summary = {
        "run_id": run_id,
        "path": str(out),
        "total": len(chosen) * len(seeds),
        "new": len(todo),
        "errors": sum(1 for r in rows if r.get("error")),
        "statuses": {s: sum(1 for r in rows if r.get("status") == s)
                     for s in sorted({r.get("status") for r in rows if r.get("status")})},
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
