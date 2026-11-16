# Experiments

All experiments share the inference setup, output format, and scoring in `EVALUATION.md`.
Run everything on **dev first** (pilot), freeze prompts, parsers, and thresholds, then
run **test**.

## Shared inference setup

**vLLM server**, one per model:

```bash
vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 32768 \
  --reasoning-parser qwen3        # older vLLM versions: deepseek_r1
vllm serve Qwen/Qwen3-32B --port 8001 --max-model-len 32768 --tensor-parallel-size 2 \
  --reasoning-parser qwen3
```

Why 2 GPUs for 32B: 32B parameters × 2 bytes (bf16) ≈ 64 GB of weights. That is tight
on one 80 GB card once the KV cache is added.

**Thinking toggle.** Same weights; only the chat-template flag changes:

```python
client.chat.completions.create(
    model=model, messages=msgs, temperature=T, top_p=P, max_tokens=MAX, seed=seed,
    extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": think}},
)
# thinking text -> response.choices[0].message.reasoning_content
# final answer  -> response.choices[0].message.content
```

**Decoding.** Fixed per mode (Qwen3 model-card recommendations):

| Mode | temperature | top_p | top_k | max_tokens |
|---|---|---|---|---|
| thinking off | 0.7 | 0.8 | 20 | 1024 |
| thinking on | 0.6 | 0.95 | 20 | 8192 |

Mode and decoding settings change together. Note that as a limitation in the write-up.
Log reasoning-token counts, and mark any output that hit `max_tokens` as `truncated`.

**Seeds.** 3 per item (`seed ∈ {0, 1, 2}`).

**Caching.** Key each request by
`sha256(model, prompt, decoding, seed, think)`. Store responses in
`runs/{exp}/{run_id}/raw.jsonl` and never re-query a cached key.

## Prompts (in `prompts/`)

`answer_system.txt` (shared by all experiments except E4 variants):

```
You answer questions about how corporate actions changed listed equity option contracts.
Use only the documents provided. If the documents do not state the answer, answer UNKNOWN.
Respond with a single JSON object and nothing else:
{"answer": <value or "UNKNOWN">, "source_id": <document id or null>, "quote": <exact text from the document that supports the answer, or null>}
```

`answer_user.j2`:

```
{% for d in documents %}[DOCUMENT id={{ d.source_id }}]
{{ d.text }}
[END DOCUMENT]
{% endfor %}
Question: {{ question }}
```

`closed_book_system.txt` (no-memo condition and the E2 probe): the same as above, but
"Use only the documents provided" becomes "Answer from your own knowledge". The JSON
format stays the same, with `source_id` and `quote` set to null.

Never put gold values, event types, or "this memo is altered" into any prompt.

---

## E1: Evidence × Thinking

**Question:** How does hallucination depend on memo access and thinking?

| Factor | Levels |
|---|---|
| evidence | `none`, `correct`, `correct+4` |
| thinking | off, on |
| model | Qwen3-8B, Qwen3-32B |
| seed | 0, 1, 2 |

- Run size: ~160 test questions × 12 cells × 3 seeds ≈ **5,760 generations**.
- `correct+4`: 4 distractors from `data/distractors/`. Correct memo position is
  randomized and balanced.

**End-to-end retrieval run (small add-on).** Index all memos (authentic + distractors)
with BM25 (`rank_bm25`), retrieve top-5 per question, and run 8B with thinking off and on.
- Measure retrieval recall@5.
- Classify each error as a retrieval miss (correct memo not retrieved) or a generation
  error (memo retrieved, answer wrong).

**Outputs:**
- Error and hallucination rate by cell.
- Abstention rate by cell.
- Unsupported-quote rate.
- Interaction plot: thinking effect by evidence level, faceted by model.

---

## E2: Memo vs. Memory

**Question:** When the memo conflicts with what the model believes, which wins?

**Step 1: closed-book probe.**
- For each lookup and derived question on E2 events, ask closed-book 5 times
  (thinking off, seeds 0–4).
- A **stable prior** is the same answer in ≥ 4 of 5 samples.
- Only stable-prior items enter the prior-retention analysis; keep the rest for
  context-faithfulness only.
- This measures observable answer agreement, not internal memory. Say so in the write-up.

**Step 2: counterfactual memos.**
- Use about 15 events (well-known and obscure).
- Perturb `adjustment_ratio`, `new_deliverable_shares`, or `effective_date` at two magnitudes:

| Field | small | large |
|---|---|---|
| ratio | 2-for-1 → 3-for-1 | 2-for-1 → 10-for-1 |
| deliverable | 150 → 160 | 150 → 1000 |
| effective date | ± 1 business day | ± 1 year |

- Update all dependent terms so each memo is internally consistent (see `DATA.md` §6).

**Step 3: runs.**
- Conditions: {authentic memo, small edit, large edit} × thinking {off, on} × 8B, 3 seeds.
- Paired: the same question appears in every condition.

**Labels per answer** (on altered trials):
- `context_adopted`: matches the edited memo
- `prior_retained`: matches the closed-book stable answer, or the authentic value
- `abstain`
- `other`

**Outputs:**
- Adoption rate vs. magnitude, split by well-known vs. obscure and by thinking.
- Authentic-trial accuracy as the reference.

---

## E3: Independent Verification

**Question:** Does a verifier remove unsupported claims from the **same** answers without
just withholding everything?

**Input.** Cached E1 outputs from the `correct` and `correct+4` conditions (both thinking
modes, both models). No regeneration.

**Verifiers.** Each one sees only the question, the asserted answer, the cited
`source_id`/`quote`, and the documents that were in context. Never gold.

| Verifier | Logic | Output |
|---|---|---|
| V0 none | Pass everything through | keep |
| V1 quote check | `source_id` exists in context, AND the quote fuzzy-matches inside that document (`rapidfuzz.fuzz.partial_ratio ≥ 90`), AND the normalized answer value appears in the quote | keep / withhold |
| V2 typed | Parse the cited document into typed fields with regex and rules (ratio, deliverable, strike rule, multiplier, effective date, symbol). Normalize units and dates. Recompute derived values with `calc/`. Compare to the asserted answer. If extraction fails or is ambiguous, withhold. | keep / withhold, plus a score |
| V3 MiniCheck (optional) | Claim = question + answer as a sentence; document = cited memo; threshold tuned on dev | keep / withhold, plus a score |

Withheld answers become `UNKNOWN`. A verifier never substitutes a different value.

**Metrics:**
- Bad claims removed.
- Bad claims kept.
- Good claims wrongly removed: false rejection rate = good claims withheld ÷ good claims before verification.
- Coverage before and after.
- Risk–coverage curves for V2 and V3, sweeping the threshold. Thresholds are calibrated on dev only.

**Cross-check with E2 (small).** Run V2 on E2 counterfactual answers. A context-grounded
verifier will "approve" answers that match the altered memo. That's expected, because it
checks support, not truth. Report it as a limitation.

---

## E4: Prompting (secondary)

- Context fixed to `correct`. Model 8B, thinking off and on, 3 seeds.

| Prompt | Change from base |
|---|---|
| P1 direct | Base system prompt without the UNKNOWN sentence |
| P2 cautious | Base prompt (UNKNOWN allowed) plus "Only answer if the document explicitly states it." |
| P3 quote-then-answer | Model must output `quote` first, then `answer` derived from it |

Compare error at **matched coverage** (only where the curves overlap). No full factorial
with E1–E3.

---

## Optional extras (only after E1–E3 are done on test)

- **FaithEval subset.** ~300 items from the counterfactual and unanswerable sets, run with
  the E1 harness (8B, thinking off and on). Shows whether the findings generalize.
- **CLI demo.** `ov ask "question"` → BM25 retrieval → answer → V2 verification → printed
  result with citation.
