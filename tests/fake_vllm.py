"""A fake vLLM server for rehearsing the whole pipeline without a GPU.

Speaks the OpenAI chat-completions protocol over real HTTP (GET /v1/models and
POST /v1/chat/completions), so the real client, retries, cache and CLI run unchanged. The
"model" is a seeded stand-in, not a language model: it is right most of the time when a memo
is in context, guesses when it is not, sometimes abstains, sometimes emits junk or hits
max_tokens, and in agent mode calls the calculator tool for derived questions.

Test support only: it reads the answer key to decide when to be right, which is exactly what
a real model must never do. Used by tests/test_end_to_end.py and scripts/dry_run.py.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DOC_RE = re.compile(r"\[DOCUMENT id=(\S+)\]\n(.*?)\n\[END DOCUMENT\]", re.DOTALL)
QUESTION_RE = re.compile(r"Question: (.*)\Z", re.DOTALL)
STRIKE_RE = re.compile(r"\$(\d+(?:\.\d+)?) (?:call|strike)|strike of \$(\d+(?:\.\d+)?)", re.I)


class FakeVLLM:
    def __init__(self, data_dir: Path, model_name: str = "Qwen/Qwen3-8B") -> None:
        self.model_name = model_name
        self.answers: dict[str, dict] = {}
        questions = {}
        for line in (data_dir / "questions" / "questions.jsonl").read_text().splitlines():
            q = json.loads(line)
            questions[q["text"]] = q
        for line in (data_dir / "questions" / "answers.jsonl").read_text().splitlines():
            a = json.loads(line)
            self.answers[a["question_id"]] = a
        self.by_text = questions
        self.requests = 0  # chat-completion calls served
        self.lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    # ---- lifecycle
    def start(self) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence
                pass

            def _send(self, code: int, body: dict) -> None:
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path.rstrip("/").endswith("/models"):
                    self._send(200, {"data": [{"id": fake.model_name, "object": "model"}]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length))
                with fake.lock:
                    fake.requests += 1
                self._send(200, fake.complete(payload))

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()

    # ---- the stand-in model
    def complete(self, payload: dict) -> dict:
        messages = payload["messages"]
        # The client's extra_body is merged into the top-level JSON body.
        think = bool(payload.get("chat_template_kwargs", {}).get("enable_thinking", False))
        tools = payload.get("tools")
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        question_text = QUESTION_RE.search(user).group(1).strip()
        docs = DOC_RE.findall(user)
        seed = payload.get("seed", 0)
        q = self.by_text.get(question_text)
        digest = hashlib.sha256(f"{question_text}|{think}|{seed}|{len(docs)}".encode()).digest()
        rng = random.Random(digest)

        reasoning = "Let me think about the memo step by step." * 5 if think else None
        if tools and any(m["role"] == "tool" for m in messages):
            tool_msg = next(m for m in reversed(messages) if m["role"] == "tool")
            result = json.loads(tool_msg["content"]).get("result")
            doc_id, doc_text = docs[0] if docs else (None, "")
            quote = doc_text.splitlines()[0] if doc_text else None
            return self._reply(json.dumps({"answer": result, "source_id": doc_id, "quote": quote}),
                               reasoning, "stop", think)  # fmt: skip
        if tools and q and q["qtype"] == "derived" and q["field"] == "adjusted_strike" and docs:
            call = self._strike_call(question_text, docs[0][1])
            if call:
                return self._reply(None, reasoning, "tool_calls", think, tool_calls=[call])

        roll = rng.random()
        if q is None:
            return self._reply('{"answer": "UNKNOWN", "source_id": null, "quote": null}',
                               reasoning, "stop", think)  # fmt: skip
        gold = self.answers[q["question_id"]]
        if think and roll < 0.03:  # ran out of tokens mid-thought
            return self._reply('{"answer": ', reasoning, "length", think)
        if roll < 0.06:
            return self._reply("I believe the answer is probably the usual one.", reasoning,
                               "stop", think)  # fmt: skip
        p_right = 0.78 if docs else 0.12
        if len(docs) > 1:
            p_right -= 0.08
        if rng.random() < 0.08:
            value: object = "UNKNOWN"
        elif gold["answerable"] and rng.random() < p_right / 0.92:
            value = gold["gold_value"]
        elif gold["answerable"]:
            value = self._wrong(gold["gold_value"], rng)
        else:
            value = rng.choice(["UNKNOWN", "UNKNOWN", True, 100])
        source_id, quote = (None, None)
        if docs and value != "UNKNOWN":
            doc_id, doc_text = docs[0] if rng.random() < 0.8 else docs[-1]
            lines = [ln for ln in doc_text.splitlines() if ln.strip()]
            hit = [ln for ln in lines if str(value) in ln]
            source_id, quote = doc_id, (hit or lines or [None])[0]
        body = json.dumps({"answer": value, "source_id": source_id, "quote": quote})
        return self._reply(body, reasoning, "stop", think)

    @staticmethod
    def _wrong(value: object, rng: random.Random) -> object:
        if isinstance(value, bool):
            return not value
        if isinstance(value, int | float):
            return value + rng.choice([1, 10, 50])
        return "2-for-1" if value != "2-for-1" else "3-for-1"

    @staticmethod
    def _strike_call(question: str, doc_text: str) -> dict | None:
        m = STRIKE_RE.search(question)
        rule = re.search(r"Strike\s+Divisor\s*:\s*(\d+(?:\.\d+)?)", doc_text, re.I)
        reduce_ = re.search(r"reduced\s+by\s+\$?(\d+(?:\.\d+)?)", doc_text, re.I)
        if not m or not (rule or reduce_):
            return None
        text = f"divide by {rule[1]}" if rule else f"reduce by {reduce_[1]}"
        args = {"strike": float(m[1] or m[2]), "rule": text}
        return {"id": "call_1", "type": "function",
                "function": {"name": "adjusted_strike", "arguments": json.dumps(args)}}  # fmt: skip

    def _reply(self, content, reasoning, finish, think, tool_calls=None) -> dict:
        message = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = reasoning
        if tool_calls:
            message["tool_calls"] = tool_calls
        n = 400 if think else 40
        return {
            "id": "chatcmpl-fake", "object": "chat.completion", "model": self.model_name,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": n,
                      "completion_tokens_details": {"reasoning_tokens": n - 40 if think else 0}},
        }  # fmt: skip
