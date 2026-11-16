"""Run tracing. Every graph node reports an event; the default sink is a JSONL file.

For hosted tracing (Langfuse or LangSmith), pass their LangChain callback handler to
`run_agent(..., callbacks=[handler])`: LangGraph forwards it, so the file trace is optional.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

Tracer = Callable[[dict[str, Any]], None]


def null_tracer(event: dict[str, Any]) -> None:
    return None


class JsonlTracer:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: dict[str, Any]) -> None:
        row = {"run_id": self.run_id, "t": round(time.time(), 3), **event}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
