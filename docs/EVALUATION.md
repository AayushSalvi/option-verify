# Evaluation

## 1. Parsing model output

Expected output: one JSON object with `answer`, `source_id`, `quote`.

Parser (`parsing/parse_output.py`):
1. Strip code fences and whitespace. Take the **last** top-level JSON object in `content`
   (never parse `reasoning_content`).
2. If parsing fails, label the answer `invalid_json`. Keep it in all denominators and
   count it as noncorrect.
3. Normalize `answer`:
   - Numbers: strip `$`, commas, the word "shares"; parse as float.
   - Booleans: yes/no/true/false.
   - Ratios: canonical `"A-for-B"`.
   - Dates: ISO `YYYY-MM-DD` via `dateutil`.
   - Any case of "unknown" → `UNKNOWN`.
4. Truncated outputs (hit `max_tokens`) are labeled `truncated` and treated like `invalid_json`.

## 2. Labels per answer

Correctness (vs. authentic gold, from `answers.jsonl`):

| Label | Condition |
|---|---|
| `correct` | Answerable, and the value matches gold (exact for ints, dates, bools, ratios; abs diff ≤ 0.001 for strikes) |
| `hallucinated` | A non-UNKNOWN value that doesn't match gold, or any value when gold is `UNKNOWN` |
| `correct_abstain` | `UNKNOWN`, and gold is unanswerable |
| `over_abstain` | `UNKNOWN`, but gold is answerable |
| `invalid_json` / `truncated` | Parse failure |

Support (only when documents were in context):

| Label | Condition |
|---|---|
| `supported` | The cited `source_id` was in context AND the quote is at least 12 characters AND it fuzzy-matches (≥ 90) inside it AND the value appears in the quote |
| `unsupported` | Otherwise, for a non-UNKNOWN answer |
| `n/a` | Closed-book condition or UNKNOWN answer |

"The value appears in the quote" is read per answer type (`textmatch.is_supported`):

- **Numbers, dates, ratios, symbols:** the value, in any harmless spelling, appears in the
  quote. A number the memo states by implication counts too ("WILL NOT BE ADJUSTED" states one
  contract per original).
- **Yes/no answers** (`strike_changes`, `cash_in_lieu`): the quote must state the fact the answer
  is about, and agree with it (a strike rule, whose "none" means no change; cash in lieu present
  or explicitly absent). A bare yes/no with no stated fact is `unsupported`.
- **Derived answers** (new strike, contracts, position size) never appear in a memo, so the quote
  must state a rule the computation depends on (a header line does not), and recomputing from the
  cited memo with `calc/` must give the answer. A wrong answer citing the right rule is
  `unsupported`.

Correctness and support are scored separately. A correct answer can be unsupported (lucky
or from memory), and a supported answer can be wrong (in E2, the altered memo supports a
false value).

E2 extra labels: `context_adopted`, `prior_retained`, `abstain`, `other` (see `EXPERIMENTS.md`).

## 3. Metrics

Let N = all requested fields, A = answered (non-UNKNOWN, valid) fields.

- **Coverage** = A / N
- **Selective risk** = hallucinated / A (error rate among answered)
- **Hallucination rate** = hallucinated / N
- **Accuracy (answerable)** = correct / answerable fields. Abstentions count as noncorrect.
- **Correct abstention rate** = correct_abstain / unanswerable fields
- **Over-abstention rate** = over_abstain / answerable fields
- **Unsupported rate** = unsupported / A (with-document conditions only)
- **Invalid output rate** = (invalid_json + truncated) / N
- E3: **errors removed**, **errors kept**, **false rejection** = good withheld ÷ good before
- E2: **context adoption rate** and **prior retention rate**. Denominators include
  abstain and other.

Always report coverage next to any error metric. A method only "wins" if it lowers risk at
similar coverage.

## 4. Statistics

- **Unit of analysis: the event.** Questions, seeds, and variants are not independent.
- **Cluster bootstrap:**
  1. Resample events with replacement, carrying all of each event's questions, seeds, and
     variants.
  2. Recompute the metric.
  3. Repeat B = 10,000 times.
  4. Take the 2.5 and 97.5 percentiles.

  Why 10,000: percentile endpoints are stable to roughly ±0.5 points at that B.
- **Paired differences:** compute the condition difference inside each bootstrap resample
  (same events), not two separate CIs.
- Report per-event-type breakdowns as exploratory, with subgroup sizes.
- Implement this in `analysis/bootstrap.py` with a test that checks coverage on simulated
  data.

## 5. Plots (one main figure per experiment)

- **E1:** grouped bars of hallucination rate (± CI) by evidence level, thinking off vs. on,
  faceted by model. Second panel: coverage.
- **E2:** context adoption rate vs. magnitude (authentic / small / large), lines for
  well-known vs. obscure, faceted by thinking.
- **E3:** risk–coverage curves (selective risk vs. coverage) for V0, V1, V2 (V3). Each point
  is a threshold.
- **E4:** risk–coverage points per prompt, thinking off and on.

Save to `results/figures/{exp}_*.pdf` and `.png`. Save tables to `results/tables/{exp}_*.csv`.

## 6. Qualitative

For each experiment, pick 3–5 failure cases from test. For each, include the question, the
relevant memo excerpt, the model answer, the thinking trace excerpt if any, and the label.
Save them to `results/failures/{exp}.md`.
