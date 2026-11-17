# Data specification

## 1. Events

Target: **30–40 events.** Events are the unit of analysis, because confidence intervals are
clustered by event.

Why 30–40:
- At a 30% error rate, the rough 95% CI half-width is `1.96 * sqrt(0.3*0.7/n)`.
  - n = 15 → ±23 points
  - n = 40 → ±14 points
- More seeds don't fix this. They only reduce sampling noise, not between-event variance.

Target mix:

| Event type | Count | Notes |
|---|---|---|
| Standard forward split | 10–12 | Mix well-known (e.g. recent mega-cap splits) and obscure tickers. E2 needs both. |
| Non-standard forward split | 6–8 | 3-for-2, 5-for-4 |
| Reverse split | 5–6 | Cash in lieu is common |
| Special cash dividend | 5–6 | Above the $12.50 per contract threshold |
| Ordinary cash dividend | 5–6 | Negative control. Must have documented "no adjustment" applicability, not just a missing memo. |

`data/events.csv` columns:

```
event_id,ticker,issuer,event_type,memo_id,memo_date,announcement_date,effective_date,memo_url,well_known,split
```

- `event_id`: `E001`…
- `well_known`: `true` / `false`. Set by the team **before** running the closed-book probe;
  the probe then measures actual familiarity.
- `split`: `dev` or `test`. About 8 dev events covering every event type; the rest are test.
  Assign once and never change.

## 2. Memo text

- Raw PDFs: `data/raw/memos/{memo_id}.pdf` (gitignored if large; keep checksums in `data/raw/checksums.txt`).
- Extracted text: `data/text/{memo_id}.txt`, produced by `pdfplumber`.
  - Strip repeated headers and footers.
  - Keep a page and character-offset map in `data/text/{memo_id}.offsets.json`, so
    evidence spans can point back to the source.
- Each memo gets a stable `source_id` = `memo_id`.

## 3. Gold labels

One file per event: `data/gold/{event_id}.json`.
- Two annotators fill it independently: `data/gold/annotations/{event_id}.{annotator}.json`.
- `ov gold-agreement` reports per-field agreement.
- Disagreements are reconciled into the final file, with a note.

```json
{
  "event_id": "E007",
  "ticker": "XYZ",
  "event_type": "split_nonstandard",
  "memo_id": "12345",
  "fields": {
    "adjustment_ratio":       {"value": "3-for-2", "answerable": true,  "evidence": "...exact quote...", "offsets": [1023, 1061]},
    "new_deliverable_shares": {"value": 150,       "answerable": true,  "evidence": "...", "offsets": [1100, 1140]},
    "strike_changes":         {"value": false,     "answerable": true,  "evidence": "...", "offsets": [1200, 1250]},
    "new_multiplier":         {"value": 100,       "answerable": true,  "evidence": "...", "offsets": [1300, 1330]},
    "contracts_per_original": {"value": 1,         "answerable": true,  "evidence": "...", "offsets": [1350, 1380]},
    "new_option_symbol":      {"value": "XYZ1",    "answerable": true,  "evidence": "...", "offsets": [1400, 1420]},
    "cash_in_lieu":           {"value": "UNKNOWN", "answerable": false, "evidence": null,  "offsets": null},
    "effective_date":         {"value": "2024-06-10", "answerable": true, "evidence": "...", "offsets": [900, 940]}
  },
  "notes": "",
  "annotators": ["A", "B"],
  "reconciled": true
}
```

Rules:
- `evidence` must be an exact substring of `data/text/{memo_id}.txt`. `ov validate-gold`
  checks this.
- `answerable: false` means the memo does not state the field. The correct model answer is `UNKNOWN`.

## 4. Questions

Generated from templates by `ov make-questions`. About 4–5 per event, so 120–200 total.

| `qtype` | Example | Gold |
|---|---|---|
| `lookup` | "After the adjustment, how many shares does one XYZ option contract deliver?" | field value |
| `derived` | "An XYZ call had a $150 strike before the 4-for-1 split. What is the adjusted strike?" | computed by `calc/` |
| `negative` | "Did XYZ's regular quarterly dividend change the strike of its listed options?" | `false` / "no adjustment" |
| `unanswerable` | A fact no OCC memo states: open interest, shares outstanding, or the closing price (`SilentField`, one per event, balanced) | `UNKNOWN` |

Each question targets exactly **one** field, so scoring is atomic. Each template has two
paraphrases; pick one per question with a fixed seed.

Every question names its event by announcement month ("the COST special cash dividend
announced in December 2023"). Some issuers have several events (four COST special dividends,
two HEI 5-for-4 splits), and a same-issuer memo can be a distractor, so without the date a
question could have two right answers.

Why unanswerable questions don't ask for gold fields the memo leaves out: every such field had
a common-sense answer (no cash in lieu in a 2-for-1 split, a 100-share deliverable after an
unadjusted dividend), so a sensible answer would have been scored as a hallucination. A
memo-silent fact has no answer in any memo. Closed-book (`none`), a model could know a closing
price from memory, so report unanswerable rows of that condition separately.

Files (questions and answers are kept **separate**):
- `data/questions/questions.jsonl`: `{question_id, event_id, qtype, field, text}`
- `data/questions/answers.jsonl`: `{question_id, gold_value, answerable, derivation}` (only `scoring/` reads this)

## 5. Distractor corpus

About 150 other OCC memos in `data/distractors/text/`, chosen to be confusable:
- same issuer, different event
- same week, different issuer
- look-alike issuer names or tickers
- superseded or amended memos

Metadata in `data/distractors/index.csv`:

```
memo_id,ticker,event_type,memo_date,distractor_kind
```

For E1's "correct + 4 distractors" condition, sample 4 per question with a fixed seed.
Prefer one of each kind where available. Place the correct memo at a random position,
balanced across positions 1–5 over the dataset.

## 6. Counterfactual memos (E2 only)

- Stored in `data/counterfactual/{event_id}/{variant_id}.txt`.
- Metadata in `data/counterfactual/index.jsonl`:
  `{variant_id, event_id, source_memo_id, field, original_value, new_value, magnitude, authentic: false}`.
- Each edit must be **internally consistent**: change every mention of the value and
  every dependent term. For example, a ratio change also updates the strike divisor and
  the contract count.
- Counterfactual gold answers are in `data/counterfactual/answers.jsonl`, separate from
  authentic gold.

## 7. Directory summary

```
data/
  events.csv
  raw/memos/*.pdf            (gitignored) + checksums.txt
  text/*.txt, *.offsets.json
  gold/E*.json               final reconciled
  gold/annotations/          per-annotator drafts
  questions/questions.jsonl
  questions/answers.jsonl    gold answers (scoring only)
  distractors/text/*.txt, index.csv
  counterfactual/            E2 only, authentic=false
  splits.json                event_id -> dev|test (frozen)
```
