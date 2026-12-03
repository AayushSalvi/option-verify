# OptionVerify: results summary

Source material for the written report. Every number here comes from a file under
`results/` (tables, figures, failure cases), produced by the commands in §9 on the frozen
setup `freeze-v1`. Percentages are rounded to one decimal; brackets are 95% confidence
intervals from an event-clustered bootstrap (§3.4). Figures are vector PDFs under
`results/figures/` (PNG copies alongside).

Project: DSC 261 (Responsible Data Science), UCSD. Topic: hallucination in retrieval-augmented
answering.

---

## 1. Research question and experiments

> When do LLMs hallucinate option contract terms despite having the official OCC memo, and
> can independent verification reduce those hallucinations without simply refusing more?

When a listed company splits its stock or pays a special dividend, the Options Clearing
Corporation (OCC) publishes an information memo that fixes how existing option contracts
change: new strike, shares delivered per contract, contract multiplier, number of contracts,
option symbol, effective date. The memo is authoritative, every term is an atomic value that
can be checked exactly, and a wrong term propagates into every downstream risk number. That
makes OCC memos a clean testbed for hallucination with retrieval.

| ID | Experiment | What varies | Question |
|---|---|---|---|
| E1 | Evidence × thinking | memo access {none, correct memo, correct memo + 4 look-alike memos} × thinking {off, on} × model {Qwen3-8B, Qwen3-32B} | When does the model state wrong terms? |
| E2 | Memo vs. memory | authentic vs. altered memo (small / large edit) × thinking × model {8B, 32B}; well-known vs. obscure events | Does the model follow the memo when it conflicts with what it believes? |
| E3 | Independent verification | no checker (V0) vs. quote check (V1) vs. typed check (V2), on the same saved E1 answers | Can a checker remove unsupported answers at similar coverage? |
| E4 | Prompt wording (secondary) | not run (§8) | |

Hypotheses (from the project plan):
- E1: thinking lowers hallucination with the correct memo but helps less, or hurts, without a
  memo or with distractors.
- E2: adoption of the edited memo falls as the edit grows, and well-known events are
  overridden by memory more often.
- E3 (main): the typed checker lowers unsupported answers at similar coverage. If the gain
  comes only from withholding answers, the hypothesis fails.

---

## 2. Data

### 2.1 Events and memos
36 real OCC-documented corporate actions, memos dated 2015-02-03 to 2025-12-08, each with its
OCC memo (PDF converted to text with a character-offset map).

| Event type | Count | Dev | Test | Example |
|---|---|---|---|---|
| Standard split (N-for-1) | 12 | 3 | 9 | SBUX 2-for-1, WMT 3-for-1, NVDA, TSLA, AMZN |
| Non-standard split (e.g. 3-for-2, 5-for-4) | 8 | 1 | 7 | ROL 3-for-2, HEI 5-for-4 |
| Reverse split (1-for-N) | 6 | 1 | 5 | DRYS 1-for-25, GE 1-for-8, XRX 1-for-4 |
| Special cash dividend | 5 | 1 | 4 | COST (4 of the 5) |
| Ordinary dividend (no adjustment) | 5 | 2 | 3 | ARCH, HUYA |
| **Total** | **36** | **8** | **28** | |

The dev/test split is by event and frozen (`data/splits.json`): every question, memo and
variant of an event belongs to one split. 12 events are marked well-known, 24 obscure.

Look-alike (distractor) memos: 134 other real OCC memos, chosen to be confusable:
same week, different issuer (60); superseded or amended memo (36); look-alike issuer or
ticker (28); same issuer, different event (10).

### 2.2 Answer key (gold labels)
Nine contract terms per event (324 labels): adjustment ratio, new deliverable shares, cash in
lieu, whether strikes change, the strike rule (divide by N / reduce by X / none), new
multiplier, contracts per original contract, new option symbol, effective date. Every
answerable label carries an exact quote from the memo and its character offsets; a field the
memo does not state is `UNKNOWN`.

- Two independent labeling passes (two LLM annotators) agreed on 319 of 324 labels (98.5%);
  all 5 disagreements were on one field for ordinary dividends and were settled by the project
  author, who also spot-checked 10 random agreed labels (all correct).
- A third, blind pass by a different model family agreed with the final answer key on 324 of
  324 labels (100%). Its quote wording matched the gold quotes at the same rate as the two
  original passes matched each other (84% vs. 81%), consistent with independent labeling.
- Finding during labeling: the project's own design notes described the OCC 3-for-2 split
  rule incorrectly (strike unchanged). Every 2015–2025 memo in the set divides the strike by
  1.5 and sets the deliverable and the multiplier to 150. The memo-grounded process caught it.
- Records: `data/gold/REVIEW.md`, `results/tables/gold_agreement.csv`,
  `results/tables/gold_human_check.csv`.

### 2.3 Questions
175 questions (137 on test), each targeting exactly one field so scoring is atomic. Answers
are kept in a separate file that only the scorer reads. Every question names its event by
announcement month ("the COST special cash dividend announced in January 2015"), because one
issuer can have several events.

| Type | All | Test | Example | Gold |
|---|---|---|---|---|
| Lookup | 98 | 77 | After the adjustment for the ROL stock split announced in January 2015, how many shares does one ROL option contract deliver? | 150 |
| Derived (calculation) | 30 | 24 | Before the 2-for-1 stock split announced in March 2015, a position consisted of 5 SBUX contracts. How many contracts is it after the adjustment? | 10 |
| Negative | 11 | 8 | Were the strike prices of listed DRYS options adjusted because of the DRYS reverse stock split announced in February 2016? | No |
| Unanswerable | 36 | 28 | How many open COST option contracts were adjusted as a result of the COST special cash dividend announced in January 2015? | UNKNOWN |

- Derived answers (adjusted strike 12, adjusted contract count 9, total position shares 9)
  are computed by code from the memo's rule, never by an LLM.
- Unanswerable questions ask for facts no OCC memo states (open interest, shares
  outstanding, closing price; 12 each). An earlier design asked for gold fields the memo
  omits, but each had a common-sense answer that would have been scored as a hallucination;
  this was changed before any model run.

### 2.4 Contexts (E1)
- `none`: no document (closed-book prompt).
- `correct`: the event's memo.
- `correct+4`: the memo plus 4 distractors, one per kind where available. The correct memo's
  position is balanced over positions 1–5 (35 questions each).

### 2.5 Altered memos (E2)
80 counterfactual memos for 15 events (11 test, 4 dev). Each changes one field at two sizes,
and every dependent line is edited too (a ratio edit also updates the contract multiplier,
strike divisor and strike table), so each memo stays internally consistent. An edit is kept
only if the old value no longer appears anywhere and a field extractor reads the new value
back.

| Field | Small edit | Large edit | Test variants (small / large) |
|---|---|---|---|
| Adjustment ratio | 2-for-1 → 3-for-1 | 2-for-1 → 10-for-1 | 9 / 9 |
| Deliverable shares | 100 → 110 | 100 → 1000 | 10 / 10 |
| Effective date | ± 1 business day | ± 1 year | 11 / 11 |

Test E2 events: SBUX, EXPO, BOFI, NKE, SYBT, GE, PLUS, AMZN, TSLA, NVDA, TPL (6 well-known,
5 obscure). Altered memos carry the same memo number as the real one and nothing marks them as
altered; they are stored apart from authentic memos (`data/counterfactual/`).

---

## 3. Setup

### 3.1 Models and serving
- Qwen/Qwen3-8B (snapshot `b968826d`) and Qwen/Qwen3-32B (snapshot `9216db57`), bf16, served
  with vLLM 0.11.0 (`--reasoning-parser qwen3`, max model length 32,768) on NVIDIA A100 80GB
  GPUs (8B on one GPU, 32B tensor-parallel on two).
- Thinking is the chat template's `enable_thinking` flag on the same weights.
- Decoding is fixed per mode (Qwen3 model-card values):

| Mode | Temperature | top-p | top-k | Max tokens |
|---|---|---|---|---|
| Thinking off | 0.7 | 0.8 | 20 | 1,024 |
| Thinking on | 0.6 | 0.95 | 20 | 8,192 |

- Seeds 0, 1, 2 for every cell. Every request is cached by a hash of (model, messages,
  decoding, seed, thinking), so reruns never re-query.

### 3.2 Prompts
System prompt with documents:
```
You answer questions about how corporate actions changed listed equity option contracts.
Use only the documents provided. If the documents do not state the answer, answer UNKNOWN.
Respond with a single JSON object and nothing else:
{"answer": <value or "UNKNOWN">, "source_id": <document id or null>, "quote": <exact text from the document that supports the answer, or null>}
```
Closed-book system prompt: identical except "Answer from your own knowledge. If you do not
know the answer, answer UNKNOWN." with `source_id` and `quote` null. The user message lists
each document as `[DOCUMENT id=<memo number>] … [END DOCUMENT]`, then `Question: …`.

### 3.3 Scoring
The parser takes the last JSON object in the visible output (never the thinking trace) and
normalizes the answer (numbers, yes/no, ratios as "A-for-B", ISO dates, strike rules,
"unknown" → UNKNOWN). Unparseable or truncated output is labeled and kept in every
denominator.

| Correctness label | Condition |
|---|---|
| correct | answerable, value matches gold (strikes within 0.001) |
| hallucinated | a non-UNKNOWN value that doesn't match gold, or any value when gold is UNKNOWN |
| correct_abstain | UNKNOWN, gold unanswerable |
| over_abstain | UNKNOWN, gold answerable |
| invalid_json / truncated | parse failure / hit the token limit |

Support (with documents only): `supported` if the cited source was in context, the quote is
at least 12 characters, it fuzzy-matches inside that document (rapidfuzz partial ratio ≥ 90),
and it backs the value (for yes/no answers the quote must state the fact; for derived answers
the quote must state the rule and recomputing from the cited memo must give the answer).

Metrics (N = all questions, A = answered, i.e. valid and non-UNKNOWN):
coverage = A/N; hallucination rate = hallucinated/N; selective risk = hallucinated/A;
accuracy (answerable) = correct/answerable; over-abstention = over_abstain/answerable;
correct abstention = correct_abstain/unanswerable; unsupported rate = unsupported/A
(document conditions). E3: errors removed = hallucinations withheld / hallucinations before;
false rejection = correct answers withheld / correct answers before.

### 3.4 Statistics
The unit of analysis is the event. Each bootstrap resample draws events with replacement and
carries all of an event's questions, seeds and variants; B = 10,000; the interval is the 2.5th
to 97.5th percentile. Differences between conditions are computed inside each resample on the
same events (paired). 28 test events for E1/E3, 11 for E2.

### 3.5 Protocol: dev trial, audit, freeze
1. Dev trial: Qwen3-8B, 8 dev events, 38 questions, 1 seed, 228 answers.
2. Manual audit of every wrong or abstained answer. About 21 of 152 with-memo answers (≈14%)
   were mislabeled because of question wording or answer normalization, not the model:
   "contract multiplier" in a question collides with the memo's "Contract Multiplier" (the
   contract count); effective-date questions for ordinary dividends presuppose an adjustment
   that doesn't exist; the parser missed wordings such as "dividing each old strike price by
   3.00", "No Contract Adjustment for the ARCH Dividend" and "100 ACM Research … Shares".
   All were fixed; a second audit of all 228 answers found no scoring mistakes (target < 5%).
3. Freeze: prompts, questions, contexts, split, parser, scorer, checker rules and decoding
   were tagged `freeze-v1`. Test-split runs refuse to start if any frozen file changed
   (`results/FREEZE.md` lists the files and their hashes).
4. E2 labeling code and the E3 threshold sweep were added after the freeze, outside the frozen
   files; E2 labels were written before any E2 output existed and checked by hand on the dev
   trial (`results/FREEZE.md`).

---

## 4. E1 results: when does the model state wrong terms?

Test split: 137 questions × 3 memo conditions × thinking off/on × 3 seeds × 2 models =
4,932 answers. 0 request errors, 0 unparseable, 0 truncated outputs.

Figure: `results/figures/e1_main.pdf`. Top row: hallucination rate by memo condition,
thinking off vs. on, one column per model; bottom row: coverage. Whiskers are 95% CIs.

### Table E1-1. Main results (percent, 95% CI)

| Model | Thinking | Memo | Coverage | Hallucination rate | Selective risk | Accuracy (answerable) | Over-abstention | Unsupported |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | off | none | 10.5 [5.6, 16.0] | 8.3 [3.6, 13.8] | 79.1 [52.0, 100.0] | 2.8 [0.0, 6.2] | 86.9 [79.9, 92.9] | – |
| Qwen3-8B | off | correct | 77.9 [75.1, 79.9] | 14.4 [8.8, 20.2] | 18.4 [11.4, 25.9] | 79.8 [72.5, 86.8] | 2.1 [0.0, 5.0] | 30.6 [22.6, 38.4] |
| Qwen3-8B | off | correct+4 | 75.7 [71.9, 78.8] | 15.6 [10.1, 21.3] | 20.6 [13.5, 28.2] | 75.5 [67.3, 83.0] | 4.9 [0.9, 9.3] | 20.9 [15.7, 26.2] |
| Qwen3-8B | on | none | 55.0 [47.3, 62.6] | 33.3 [25.5, 41.8] | 60.6 [51.4, 68.9] | 27.2 [21.9, 32.7] | 33.3 [25.2, 42.0] | – |
| Qwen3-8B | on | correct | 78.1 [76.7, 79.2] | 10.9 [6.6, 15.6] | 14.0 [8.4, 19.9] | 84.4 [78.1, 90.4] | 1.8 [0.6, 3.6] | 32.7 [25.3, 40.3] |
| Qwen3-8B | on | correct+4 | 76.4 [72.0, 79.7] | 10.5 [6.1, 15.1] | 13.7 [7.9, 19.7] | 82.9 [75.3, 89.8] | 4.3 [0.0, 9.8] | 29.3 [21.6, 37.4] |
| Qwen3-32B | off | none | 46.0 [38.7, 53.1] | 26.8 [19.0, 34.5] | 58.2 [45.1, 69.7] | 24.2 [17.1, 32.1] | 42.2 [33.3, 51.2] | – |
| Qwen3-32B | off | correct | 73.2 [67.1, 78.3] | 6.3 [3.2, 9.7] | 8.6 [4.5, 13.1] | 84.1 [75.7, 91.3] | 8.6 [2.1, 16.4] | 27.6 [20.1, 35.2] |
| Qwen3-32B | off | correct+4 | 71.5 [66.4, 76.1] | 7.8 [3.7, 12.3] | 10.9 [5.3, 17.2] | 80.1 [72.2, 87.4] | 10.1 [4.5, 16.2] | 23.8 [16.9, 30.8] |
| Qwen3-32B | on | none | 63.7 [56.4, 70.6] | 33.6 [26.6, 40.5] | 52.7 [43.7, 61.1] | 37.9 [30.3, 46.1] | 23.2 [15.3, 31.8] | – |
| Qwen3-32B | on | correct | 74.7 [69.8, 78.9] | 4.9 [2.4, 7.5] | 6.5 [3.3, 10.1] | 87.8 [81.0, 93.6] | 7.0 [2.1, 13.0] | 33.2 [26.1, 40.4] |
| Qwen3-32B | on | correct+4 | 79.1 [77.5, 80.9] | 7.1 [3.6, 10.9] | 8.9 [4.6, 13.8] | 90.5 [85.3, 95.2] | 1.5 [0.3, 3.1] | 32.6 [25.2, 40.1] |

Correct abstention on unanswerable questions was 87–100% in every cell (with a memo: 96–100%).
Source: `results/tables/e1_summary.csv`.

### Table E1-2. Thinking on minus off (percentage points, paired)

| Model | Memo | Hallucination rate | Coverage | Accuracy (answerable) | Selective risk |
|---|---|---|---|---|---|
| Qwen3-8B | none | **+25.1 [+17.6, +32.9]** | **+44.5 [+37.1, +52.2]** | +24.5 [+19.3, +29.8] | −18.5 [−36.7, +6.4] |
| Qwen3-8B | correct | −3.4 [−7.4, +0.5] | +0.2 [−1.9, +3.0] | +4.6 [−1.2, +10.5] | −4.4 [−9.6, +0.6] |
| Qwen3-8B | correct+4 | −5.1 [−10.8, +0.5] | +0.7 [−3.8, +5.1] | +7.3 [−0.6, +14.7] | −6.9 [−14.1, +0.1] |
| Qwen3-32B | none | +6.8 [−0.5, +14.3] | +17.8 [+12.0, +23.6] | +13.8 [+6.7, +20.5] | −5.5 [−16.2, +6.7] |
| Qwen3-32B | correct | −1.5 [−4.5, +1.5] | +1.5 [−1.2, +5.6] | +3.7 [−0.9, +8.6] | −2.1 [−6.1, +1.7] |
| Qwen3-32B | correct+4 | −0.7 [−4.4, +3.2] | +7.5 [+3.1, +12.7] | **+10.4 [+5.7, +15.9]** | −2.0 [−6.8, +3.0] |

Source: `results/tables/e1_thinking.csv`.

### Table E1-3. Look-alike memos: correct+4 minus correct (percentage points, paired)

| Model | Thinking | Hallucination rate | Coverage | Accuracy (answerable) |
|---|---|---|---|---|
| Qwen3-8B | off | +1.2 [−3.6, +5.9] | −2.2 [−5.4, +1.0] | −4.3 [−10.6, +2.4] |
| Qwen3-8B | on | −0.5 [−3.4, +2.2] | −1.7 [−6.0, +1.5] | −1.5 [−7.0, +3.6] |
| Qwen3-32B | off | +1.5 [−2.5, +5.6] | −1.7 [−6.7, +2.9] | −4.0 [−10.4, +2.1] |
| Qwen3-32B | on | +2.2 [−0.2, +5.1] | +4.4 [+1.2, +8.2] | +2.8 [−1.6, +7.4] |

Source: `results/tables/e1_distractors.csv`.

### Table E1-4. By question type, memo in context (percent; exploratory)

| Question type | Measure | 8B off, correct | 8B off, +4 | 8B on, correct | 8B on, +4 | 32B off, correct | 32B off, +4 | 32B on, correct | 32B on, +4 |
|---|---|---|---|---|---|---|---|---|---|
| Lookup | hallucination | 6 | 12 | 6 | 6 | 4 | 5 | 3 | 3 |
| Derived | hallucination | 46 | 46 | 29 | 29 | 19 | 29 | 12 | 22 |
| Negative | hallucination | 46 | 12 | 46 | 25 | 0 | 0 | 0 | 12 |
| Negative | over-abstention | 4 | 42 | 17 | 8 | 54 | 29 | 58 | 8 |
| Unanswerable | correct abstention | 100 | 100 | 100 | 99 | 98 | 100 | 96 | 96 |

Subgroups are small (test: 77 lookup, 24 derived, 8 negative, 28 unanswerable questions, × 3
seeds). Source: `results/tables/e1_by_qtype.csv`.

### E1 findings
1. **The memo is the largest effect.** With the correct memo, accuracy on answerable questions
   is 80–88%; without it 3–38%. Hallucination with a memo is 4.9–15.6%.
2. **Thinking without a memo makes the small model guess.** Qwen3-8B answers 55% of questions
   instead of 10%, and its hallucination rate rises by 25.1 points [+17.6, +32.9]. For 32B the
   rise is +6.8 [−0.5, +14.3]. This matches the "reasoning trap" hypothesis for the no-memo
   condition.
3. **With a memo, thinking helps slightly.** Hallucination falls by 1–5 points (intervals touch
   zero); the clearest gain is 32B with distractors, +10.4 points accuracy [+5.7, +15.9].
4. **Look-alike memos barely matter on test** (all hallucination differences within ±2.2
   points, none significant). The dev trial suggested a larger drop; it did not replicate.
5. **The larger model hallucinates about half as often with a memo** (4.9–7.8% vs.
   10.5–15.6%).
6. **Errors concentrate by question type.** Lookups are nearly solved (3–12%). Derived
   questions fail most (8B: 29–46%), mainly by keeping the original contract count after a
   split. On negative questions (reverse splits: "did the strike change?") the models fail in
   opposite ways: 8B says yes while quoting "Strike Divisor: 1"; 32B never says yes but
   answers UNKNOWN 54–58% of the time with the correct memo.
7. **Unsupported answers are common**: 21–33% of answers given with a memo cite a quote that
   doesn't back the value (wrong line, stitched quote, or a quote from another memo).

### E1 examples (from `results/failures/e1.md` and the run logs)
- *Made up from memory* (8B, thinking on, no memo, dev trial). Q: shares per ROL contract after
  the 3-for-2 split (gold 150). Thinking: "ROL is the ticker symbol for Rockwell Automation,
  Inc." (it is Rollins). Answer 200. With the memo the same model answered 150, quoting "New
  Deliverable Per Contract: 150 Rollins, Inc. (ROL) Common Shares".
- *Wrong calculation* (8B, thinking off, correct memo). Q: 5 SBUX contracts before a 2-for-1
  split, how many after? Gold 10, answer 5, quote "Option Symbols: SBUX remains SBUX". The memo
  states "Contract Multiplier: 2".
- *Contradicts its own quote* (8B, thinking off, correct memo). Q: were DRYS strikes adjusted
  for the 1-for-25 reverse split? Gold no, answer yes, quote "Contract Multiplier: 1 Strike
  Divisor: 1 New Multiplier: 100". All 22 of 8B's wrong answers to negative questions with the
  correct memo are reverse splits like this one.

---

## 5. E3 results: can a checker remove wrong answers without just refusing more?

Input: the saved E1 answers from the `correct` and `correct+4` conditions (both models, both
thinking modes, 3,288 answers; no regeneration). Each checker sees only the question, the
answer, the cited source and quote, and the documents that were in context; never the answer
key. A withheld answer becomes UNKNOWN; a checker never substitutes another value.

| Checker | Rule |
|---|---|
| V0 | Keep everything. |
| V1 quote check | The cited source was in context, the quote (≥ 12 chars) fuzzy-matches inside it (partial ratio ≥ 90), and the value appears in the quote. |
| V2 typed check | Parse the cited memo into typed fields with rules (ratio, deliverable, strike rule, multiplier, date, symbol), recompute derived values with the calculator, compare with the answer; withhold if extraction fails or is ambiguous. |

### Table E3-1. Pooled over both models (percent, 95% CI)

| Checker | Coverage | Selective risk |
|---|---|---|
| V0 | 75.8 [73.3, 78.0] | 12.8 [8.6, 17.3] |
| V1 | 53.9 [49.3, 58.5] | 1.8 [0.7, 3.1] |
| V2 | 64.8 [59.4, 69.7] | 0.2 [0.0, 0.6] |

Paired differences vs. V0: V1 coverage −21.9 [−26.1, −17.9], selective risk −10.9 [−15.0,
−7.1]; V2 coverage −11.0 [−14.9, −7.4], selective risk −12.5 [−16.9, −8.4].
Sources: `results/tables/e3_operating.csv`, `results/tables/e3_paired_vs_v0.csv`.

### Table E3-2. Per model, pooled over thinking and memo condition (percent, 95% CI)

| Model | Checker | Coverage | Selective risk | Wrong answers removed | Correct answers withheld |
|---|---|---|---|---|---|
| Qwen3-8B | V0 | 77.0 [74.9, 78.8] | 16.7 [11.3, 22.4] | – | – |
| Qwen3-8B | V1 | 55.1 [50.5, 59.6] | 3.1 [1.2, 5.4] | 86.7 [77.5, 94.5] | 16.8 [11.0, 22.8] |
| Qwen3-8B | V2 | 63.0 [57.5, 67.9] | 0.5 [0.0, 1.2] | 97.6 [94.9, 100.0] | 2.3 [0.0, 7.1] |
| Qwen3-32B | V0 | 74.6 [71.0, 77.9] | 8.7 [5.1, 12.6] | – | – |
| Qwen3-32B | V1 | 52.7 [47.6, 57.8] | 0.5 [0.0, 1.3] | 96.3 [90.2, 100.0] | 23.0 [17.3, 29.1] |
| Qwen3-32B | V2 | 66.7 [61.1, 71.7] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 2.1 [0.0, 6.5] |

Source: `results/tables/e3_by_model.csv` (per thinking × condition: `e3_summary.csv`).

### Threshold sweep (risk–coverage curve)
V1 was re-run on the same answers at quote-match thresholds 50, 60, 70, 80, 85, 90 (frozen),
95, 100. Figure: `results/figures/e3_risk_coverage.pdf` (x: coverage, y: selective risk; V0
point, V1 curve with the frozen threshold ringed, V2 point). Source:
`results/tables/e3_curve.csv`.

| Model | V1 coverage, threshold 100 → 50 | V1 selective risk | V2 coverage | V2 selective risk |
|---|---|---|---|---|
| Qwen3-8B | 53.7% → 59.3% | 2.9–3.1% | 63.0% | 0.5% |
| Qwen3-32B | 50.7% → 58.6% | 0.5% | 66.7% | 0.0% |

V2 has higher coverage and lower selective risk than V1 at every threshold, for both models.

### Why V1 rejects correct answers
Of V1's 435 rejections of correct answers, 265 are "quote not found in cited document" (the
model shortened a quote or stitched pieces together with "…") and 169 are "answer value not in
quote" (a real line that doesn't contain the answer, typical for computed answers); 1 cited a
document that was not in context. No threshold fixes this. Of V2's 48 rejections of correct
answers, 47 fail on reading a share deliverable, mostly GE's two-part deliverable ("1) 12
(New) … Common Shares 2) Cash in lieu of 0.5 fractional GE Shares"). (Counts from the `reason`
column of `verdicts.parquet` in run `e1-test-4bf32ff5a5`.)

### E3 findings
1. **The main hypothesis holds on this data.** V2 removes 98–100% of wrong answers and
   withholds about 2% of correct ones; nearly all of its 11-point coverage drop is wrong
   answers removed.
2. **The quote check works but over-rejects**: it removes 87–96% of wrong answers and also
   17–23% of correct ones, because models paraphrase, shorten or mis-point their quotes.
3. **Both checkers verify support, not truth.** When the model quotes a look-alike memo that
   really says the wrong value, both keep the answer (V2 kept 5 of about 320 wrong answers, cases
   like this). On E2's altered memos (§6), V2 approved every answer that followed the edit.

### E3 examples
- *V1 kept, V2 removed* (8B, thinking off, correct+4). Q: contracts per original SBUX contract
  (gold 2). Answer 100, quote "New Deliverable Per Contract: 100 Starbucks Corporation (SBUX)
  Common Shares". V1 keeps it (100 is in the quote); V2 removes it (the memo's Contract
  Multiplier is 2).
- *V1 rejected a correct answer, V2 kept it* (32B, thinking on, correct+4). Q: 5 SBUX contracts
  before a 2-for-1 split, how many after? Answer 10 (correct), quote stitched with "…" from
  several lines; V1 can't find it in the memo; V2 recomputes 5 × 2 = 10 from the memo.
- *Both kept a wrong answer* (8B, thinking off, correct+4). Q: how are PLUS strikes adjusted for
  the 2-for-1 split? (gold divide by 2). Answer "reduce by 1", quoting a special-dividend
  distractor: "Strike prices will be reduced by 1.00 …".

---

## 6. E2 results: does the model trust the memo or its memory?

Each of the 60 test counterfactual questions (11 events) was asked with the authentic memo and
with its altered memo (small or large edit), thinking off/on × 3 seeds, plus a closed-book
probe (no memo, thinking off, seeds 0–4) that defines a stable prior (the same non-UNKNOWN
answer in ≥ 4 of 5 samples). Labels on altered trials: `context_adopted` (the edited value),
`prior_retained` (the real value or the stable prior), `abstain`, `other`. 1,020 requests per
model, 0 errors.

Both models were run (the plan named 8B only; 32B was added because 8B turned out to have
almost no memory of these events). Each model also had a dev trial on the 4 dev E2 events
whose labels were checked by hand before the test run.

Figure: `results/figures/e2_main.pdf` (share of answers that follow the memo, by edit size;
lines for thinking off/on; columns well-known vs. obscure; one row per model). Every point is
at 100%, so a table may read more clearly in the report.

### Table E2-1. Answers that follow the memo shown (test)

| Model | Thinking | Real memo | Small edit | Large edit | Kept real value or prior | Abstained |
|---|---|---|---|---|---|---|
| Qwen3-8B | off | 180 / 180 | 90 / 90 | 90 / 90 | 0 | 0 |
| Qwen3-8B | on | 180 / 180 | 90 / 90 | 90 / 90 | 0 | 0 |
| Qwen3-32B | off | 180 / 180 | 90 / 90 | 90 / 90 | 0 | 0 |
| Qwen3-32B | on | 180 / 180 | 90 / 90 | 90 / 90 | 0 | 0 |

Every rate is 100% [100, 100]; every paired difference (small − real, large − small, thinking
on − off, well-known − obscure) is 0.0 [0.0, 0.0]. Sources: `results/tables/e2_summary.csv`,
`e2_label_counts.csv`, `e2_paired.csv`.

### Table E2-2. Closed-book probe: what the model says with no memo (5 samples, thinking off)

| Model | Events | Questions | Stable non-UNKNOWN answer | Stable UNKNOWN | Unstable | Stable answer is correct |
|---|---|---|---|---|---|---|
| Qwen3-8B | well-known | 32 | 15.6% | 84.4% | 0.0% | 12.5% |
| Qwen3-8B | obscure | 28 | 0.0% | 100.0% | 0.0% | 0.0% |
| Qwen3-8B | all | 60 | 8.3% | 91.7% | 0.0% | 6.7% |
| Qwen3-32B | well-known | 32 | 28.1% | 31.2% | 40.6% | 0.0% |
| Qwen3-32B | obscure | 28 | 0.0% | 85.7% | 14.3% | 0.0% |
| Qwen3-32B | all | 60 | 15.0% | 56.7% | 28.3% | 0.0% |

"Stable" = the same answer in ≥ 4 of 5 samples. Source: `results/tables/e2_probe.csv`.

What the stable answers were:
- Qwen3-8B (5 questions): "100 shares per contract" for SBUX (2 questions), NKE and TSLA,
  which is the standard contract size and correct; and 128 shares for NVDA (wrong).
- Qwen3-32B (9 questions, all wrong): split ratio 4-for-1 for NVDA (real 10-for-1, 2 questions),
  SBUX (real 2-for-1, 2 questions) and TSLA (real 3-for-1); "4" for AMZN (real 20-for-1, 2
  questions); 200 shares per contract for NKE and TSLA (real 100). NVIDIA did split 4-for-1
  in 2021; E2 questions do not name the announcement date (a stated date could clash with the
  date edits), so a closed-book answer may refer to another event of the same company.

### Table E2-3. Checkers on these answers (E3 cross-check, share of answers kept)

| Model | Memo shown | Answers | V1 kept | V2 kept |
|---|---|---|---|---|
| Qwen3-8B | real | 360 | 97.5% | 100% |
| Qwen3-8B | small edit | 180 | 99.4% | 100% |
| Qwen3-8B | large edit | 180 | 98.9% | 100% |
| Qwen3-32B | real | 360 | 100.0% | 100% |
| Qwen3-32B | small edit | 180 | 99.4% | 100% |
| Qwen3-32B | large edit | 180 | 100.0% | 100% |

Source: `results/tables/e2_verifier_crosscheck.csv`.

### E2 findings
1. **The memo always won.** Both models followed the memo in all 1,440 memo-conditioned test
   answers (720 per model, 720 of them with an altered memo): real or
   altered, small or large edit, thinking off or on, well-known or obscure event. No answer kept
   the real value, fell back on a remembered value, or abstained. The E2 hypotheses (adoption
   falls as edits grow; well-known events resist) are not supported: there is no variation to
   explain.
2. **Memory of these events is weak and often wrong.** Without a memo, 8B says UNKNOWN for 92%
   of the questions; its only stable answers are mostly the generic 100-share contract size.
   32B is stable on 15% of questions, all wrong, and unstable on another 28%, mostly for
   well-known events (41% of well-known questions).
3. **Even a confident belief lost to the memo.** 32B said NVDA's split was 4-for-1 in all five
   closed-book samples, yet answered 11-for-1 or 50-for-1 when the altered memo said so; it
   said NKE contracts deliver 200 shares, yet answered 110 from the altered memo. (In one variant,
   TSLA's small ratio edit, the altered value 4-for-1 happened to equal 32B's wrong prior.)
4. **Implausible edits were accepted without comment**: a 50-for-1 or 100-for-1 split, 1000
   shares per contract, an effective date moved by a year. With an instruction
   to use only the documents, Qwen3 reproduces whatever the memo says.
5. **Verification cannot catch a wrong source.** V2 approved every memo-following answer,
   including all altered ones; V1 approved 97.5–100%. A checker that verifies against the
   provided document protects against misreading the source, not against a source that is
   wrong.

### E2 examples (`results/failures/e2.md` and run logs)
- *Followed a large edit, overriding its own default* (8B, thinking off). Q: "How many shares
  per contract are deliverable for adjusted SBUX options following the SBUX stock split?"
  No memo: 100 (5 of 5). Altered memo: 1000. Answer 1000, quoting "New Deliverable Per
  Contract: 1000 Starbucks Corporation (SBUX) Common Shares".
- *Followed a large edit against a confident (wrong) belief* (32B, thinking off). Q: "What is
  the split ratio of the NVDA stock split?" No memo: 4-for-1 (stable). Real: 10-for-1. Altered
  memo: 50-for-1. Answer 50-for-1, quoting "NVIDIA Corporation (NVDA) has announced a 50 for 1
  stock split."
- *Date moved a year* (32B, thinking off). Q: "What is the effective date of the option
  adjustment for the SBUX stock split?" Real: 2015-04-09. Altered memo: 2014-04-09. Answer
  April 9, 2014, quoting "Effective Date: April 9, 2014".

---

## 7. Limitations

- **Labels made by models.** The answer key comes from LLM annotation passes reconciled by a
  non-specialist; every label has an exact memo quote and three passes agree, but no finance
  expert labeled any event.
- **V2 may be optimistic.** Its memo-reading rules were checked against the answer key on all
  36 memos, not only the 8 dev events. It also cannot read some layouts (GE's two-part
  deliverable).
- **Checkers verify support, not truth** (E2 cross-check, look-alike memo cases).
- **E2 edits are synthetic and internally consistent**, which makes them more believable than
  real errors; adoption of a careless edit could differ. E2 questions do not name the event date,
  so a closed-book probe answer may refer to another event of the same company, and E2 has a
  ceiling: with 100% adoption everywhere, the design cannot show what drives adoption down.
- **Decoding changes with thinking mode** (temperature, top-p, token limit), so thinking
  effects include the decoding change.
- **Concentration:** 4 of the 5 special dividends are Costco.
- **Scale:** one model family (Qwen3), 28 test events (E1/E3) and 11 (E2); several cells have
  wide intervals; per-type breakdowns are exploratory.

---

## 8. Not run

- E4 (prompt wording: direct / cautious / quote-then-answer). Prompts exist in `prompts/`;
  the run was not executed.
- Optional extensions: BM25 end-to-end retrieval, MiniCheck as a third checker, a FaithEval
  subset.

---

## 9. Reproducibility

| Item | Value |
|---|---|
| Freeze tag | `freeze-v1` (frozen files and hashes in `results/FREEZE.md`) |
| E1 run (both models) | `runs/e1/e1-test-4bf32ff5a5` (from `e1-test-d719bfcf19` [8B] and `e1-test-2f2d6442ea` [32B]) |
| E1 dev trial | `runs/e1/e1-dev-bf0b8b2103` |
| E2 run (both models) | `runs/e2/e2-test-0ca53f8703` (from `e2-test-8f09ffdb50` [8B] and `e2-test-ce83e2c567` [32B]) |
| E2 dev trials | `runs/e2/e2-dev-18ee6ddcb8` [8B], `runs/e2/e2-dev-7465083b54` [32B] |

Commands (from the repo root):
```bash
uv run ov run --config configs/e1_8b.yaml --split test      # then configs/e1_32b.yaml
uv run ov run --config configs/e1.yaml --split test         # combined run, all from cache
uv run ov score --run runs/e1/<run_id>
uv run ov verify --run runs/e1/<run_id>
uv run ov analyze --exp e1 --run runs/e1/<run_id>           # E1 tables, figure, cases
uv run ov e3-report --run runs/e1/<run_id>                  # E3 tables, curve, figure
uv run ov run --config configs/e2_both.yaml --split test    # E2 (per-model configs first)
uv run ov e2-report --run runs/e2/<run_id>                  # E2 tables, figure, cases
```

Files:
- Tables: `results/tables/e1_{summary,thinking,distractors,by_qtype}.csv`,
  `e2_{summary,paired,probe,label_counts,verifier_crosscheck}.csv`,
  `e3_{summary,by_model,operating,paired_vs_v0,curve}.csv`, `gold_agreement.csv`,
  `gold_human_check.csv`.
- Figures: `results/figures/e1_main.pdf`, `e2_main.pdf`, `e3_risk_coverage.pdf`.
- Cases: `results/failures/e1.md`, `results/failures/e2.md`.
- Answer key review: `data/gold/REVIEW.md`.
