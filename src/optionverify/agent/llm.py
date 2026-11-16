"""Chat-with-tools interface for the agent, plus the OpenAI-compatible (vLLM) implementation.

The graph depends only on `ChatLLM`, so tests drive it with a scripted model and the real run
swaps in `OpenAIChatLLM`. The model is frozen: thinking is the same `enable_thinking` flag and
decoding comes from configs/models.yaml, as in E1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from optionverify.config import Decoding


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class AssistantMessage:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)

    def to_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in self.tool_calls
            ]
        return msg


class ChatLLM(Protocol):
    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantMessage: ...


def parse_tool_calls(raw_calls: Any) -> list[ToolCall]:
    """Malformed argument JSON becomes {"__invalid__": raw} so the tool node can report it."""
    calls = []
    for c in raw_calls or []:
        try:
            args = json.loads(c.function.arguments or "{}")
            if not isinstance(args, dict):
                args = {"__invalid__": c.function.arguments}
        except json.JSONDecodeError:
            args = {"__invalid__": c.function.arguments}
        calls.append(ToolCall(id=c.id, name=c.function.name, arguments=args))
    return calls


class OpenAIChatLLM:
    """vLLM's OpenAI-compatible endpoint. Needs the server started with
    --enable-auto-tool-choice --tool-call-parser hermes (scripts/serve_8b.sh)."""

    def __init__(
        self, base_url: str, model: str, decoding: Decoding, think: bool = False, seed: int = 0
    ) -> None:
        from openai import OpenAI

        self._api = OpenAI(base_url=base_url, api_key="EMPTY", max_retries=2, timeout=600)
        self.model, self.decoding, self.think, self.seed = model, decoding, think, seed

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantMessage:
        d = self.decoding
        resp = self._api.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=d.temperature,
            top_p=d.top_p,
            max_tokens=d.max_tokens,
            seed=self.seed,
            extra_body={
                "top_k": d.top_k,
                "chat_template_kwargs": {"enable_thinking": self.think},
            },
        )
        msg = resp.choices[0].message
        return AssistantMessage(msg.content, parse_tool_calls(msg.tool_calls))
