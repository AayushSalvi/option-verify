"""OpenAI-compatible client for vLLM.

Phase 8. Spec: EXPERIMENTS.md "Shared inference setup".

TODO
- Thinking toggle: extra_body={"chat_template_kwargs": {"enable_thinking": think}}.
- Decoding fixed per mode from configs/models.yaml.
- Retry with backoff.
- Disk cache keyed by sha256(model, prompt, decoding, seed, think); never re-query a key.
- Capture content, reasoning_content, token counts, and finish_reason.
"""
