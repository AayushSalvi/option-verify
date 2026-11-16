"""OpenAI-compatible async client for vLLM, with a disk cache.

Phase 8. Spec: docs/EXPERIMENTS.md "Shared inference setup".

- Thinking is toggled with `chat_template_kwargs.enable_thinking`; nothing else changes.
- Decoding is fixed per mode (configs/models.yaml) and is part of the cache key.
- A request is keyed by sha256(model, messages, decoding, seed, think) and is never sent twice:
  a hit in the cache costs nothing.
- Transient failures are retried with backoff. A request that still fails raises
  `InferenceError`, is never cached, and is recorded by the caller (nothing is dropped).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from optionverify.config import Decoding, canonical_json


@dataclass(frozen=True)
class Request:
    model: str  # HF checkpoint name served by vLLM, e.g. Qwen/Qwen3-8B
    messages: list[dict[str, str]]
    think: bool
    seed: int
    decoding: Decoding


@dataclass(frozen=True)
class Response:
    content: str | None
    reasoning_content: str | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None


class InferenceError(RuntimeError):
    """A request failed after all retries."""


def request_key(req: Request) -> str:
    payload = {
        "model": req.model,
        "messages": req.messages,
        "decoding": req.decoding.model_dump(mode="json"),
        "seed": req.seed,
        "think": req.think,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class DiskCache:
    """Append-only JSONL cache: key -> Response. Safe to reopen; a torn last line is ignored."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._items: dict[str, Response] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._items[row["key"]] = Response(**row["response"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: str) -> Response | None:
        return self._items.get(key)

    def put(self, key: str, response: Response) -> None:
        self._items[key] = response
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "response": asdict(response)}) + "\n")


# A transport takes the chat-completions kwargs and returns the raw API response object.
Transport = Callable[..., Awaitable[Any]]


def _retryable(exc: Exception) -> bool:
    import openai

    if isinstance(exc, openai.APIConnectionError | openai.RateLimitError):
        return True  # APITimeoutError is a subclass of APIConnectionError
    return isinstance(exc, openai.APIStatusError) and exc.status_code >= 500


def _reasoning_text(message: Any) -> str | None:
    # vLLM's reasoning parser uses `reasoning_content`; newer versions also expose `reasoning`.
    for name in ("reasoning_content", "reasoning"):
        value = getattr(message, name, None)
        if value:
            return value
    return None


def parse_completion(raw: Any) -> Response:
    choice = raw.choices[0]
    usage = getattr(raw, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    return Response(
        content=choice.message.content,
        reasoning_content=_reasoning_text(choice.message),
        finish_reason=choice.finish_reason,
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        completion_tokens=getattr(usage, "completion_tokens", None),
        reasoning_tokens=getattr(details, "reasoning_tokens", None),
    )


class VLLMClient:
    """One client per served model (one vLLM endpoint)."""

    def __init__(
        self,
        base_url: str,
        cache: DiskCache,
        *,
        transport: Transport | None = None,
        max_retries: int = 4,
        backoff: float = 2.0,
        timeout: float = 600.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.cache = cache
        self.max_retries = max_retries
        self.backoff = backoff
        self._sleep = sleep
        self.requests_sent = 0  # network calls made, for "reruns are all cache hits"
        if transport is None:
            from openai import AsyncOpenAI

            api = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=0)
            transport = api.chat.completions.create
        self._transport = transport

    async def complete(self, req: Request) -> tuple[Response, bool]:
        """Return (response, was_cached)."""
        key = request_key(req)
        hit = self.cache.get(key)
        if hit is not None:
            return hit, True
        kwargs = dict(
            model=req.model,
            messages=req.messages,
            temperature=req.decoding.temperature,
            top_p=req.decoding.top_p,
            max_tokens=req.decoding.max_tokens,
            seed=req.seed,
            extra_body={
                "top_k": req.decoding.top_k,
                "chat_template_kwargs": {"enable_thinking": req.think},
            },
        )
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                self.requests_sent += 1
                response = parse_completion(await self._transport(**kwargs))
            except Exception as exc:  # noqa: BLE001 - classified below
                last = exc
                if not _retryable(exc) or attempt == self.max_retries:
                    break
                await self._sleep(self.backoff * 2**attempt * (0.5 + random.random()))
            else:
                self.cache.put(key, response)
                return response, False
        raise InferenceError(f"{type(last).__name__}: {last}") from last
