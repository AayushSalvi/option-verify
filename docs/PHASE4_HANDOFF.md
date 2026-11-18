# Phase 4 handoff: human check of the gold labels

**For:** Aditya (or an AI assistant working for him; see "Who does the labeling" first).
**From:** Aayush, 2026-11-16. **Time:** about 3–6 hours for all 36 events.

## 1. Why this is needed

OptionVerify asks: when an LLM is given the official OCC memo, does it still invent option
contract terms (new strike, deliverable, symbol, ...), and can an independent verifier catch
that without just refusing more? Every score in E1–E4 is computed against the **gold labels**
in `data/gold/E001.json` ... `E036.json`: 9 contract terms per event, each backed by an exact
quote from the memo. If a gold label is wrong, every model is scored against a wrong answer.
Background: `docs/PROJECT.md` (the study) and `docs/DATA.md` §3 (the gold format).

What exists now:

| Step | Status |
|---|---|
| 36 events, memo PDFs, memo text with offsets | done (Phases 2–3) |
| Two independent labeling passes over all 36 events | done, but both passes were **LLMs** (`opus`, `fable`), not people |
| Agreement between the two passes | 98.5% (319 of 324 labels), `results/tables/gold_agreement.csv` |
| Disagreements resolved, 10 labels spot-checked | done by Aayush, recorded in `data/gold/REVIEW.md` |
| Final gold, validated | 36 files, 0 errors, 0 warnings |

The roadmap calls for **human** annotators. Right now the labels come from two models plus a
non-specialist review, and the write-up has to state that as a limitation. Your pass fixes it:

1. You label all 36 events **blind**, from the memos only.
2. `ov gold-check` compares your labels with the final gold, field by field.
3. Every disagreement is settled against the memo. Gold is corrected where it is wrong.
4. The write-up reports "human vs gold agreement = X%" with the outcomes.

## 2. Who does the labeling

The point of this pass is that **a person reads each memo and decides each value.**

- An AI assistant **may**: run the commands below, create and save the files, fix JSON syntax,
  fix a quote that fails to match because of spacing or line breaks, and explain an error message.
- An AI assistant **must not**: choose any value, or open any file in the blind list (section 3).
- If an AI chooses the values anyway, use the annotator name `aditya-ai` instead of `aditya`
  and tell Aayush. It is then a third model pass, and the write-up cannot call it human
  annotation. It is still useful as a cross-check, but it does not remove the limitation.

## 3. Blind rules

Until your 36 files are finished and `ov gold-check` has run, **do not open**:

- `data/gold/E*.json` (final gold), `data/gold/annotations/` (the two model passes),
  `data/gold/reconcile/`, `data/gold/REVIEW.md`
- `results/tables/gold_agreement.csv`
- `data/questions/answers.jsonl`, `data/counterfactual/answers.jsonl`
- the git history or diffs of any of these

Also don't ask Aayush for the answers. Allowed: the memos (`data/text/`, `data/raw/memos/`),
`data/events.csv`, `data/gold/ANNOTATION_GUIDE.md`, and everything in `docs/`.

## 4. Read first (20 minutes)

1. `data/gold/ANNOTATION_GUIDE.md`. **These are the rules.** It defines the 9 fields, the
   value formats, when to answer `UNKNOWN`, and the event-type patterns.
2. `docs/DOMAIN.md`, for background on splits and dividends. One known error: its non-standard
   (3-for-2) split section is outdated. Real OCC memos divide the strike by 1.5 and set the
   deliverable **and** multiplier to 150. Where `DOMAIN.md` and the guide disagree, follow the
   guide, and always follow the memo.

## 5. Steps

All commands run from the repo root.

```bash
git checkout aditya && git pull origin aayush   # brings in this handoff and `ov gold-check`
uv sync
uv run ov gold-template all --annotator aditya --ann-dir data/gold/human
```

That creates `data/gold/human/E001.aditya.json` ... `E036.aditya.json`, each with every
field blank. Keep your files in `data/gold/human/`, **not** in `data/gold/annotations/`. That
folder feeds the existing gold, and a third annotator there would confuse `ov gold-merge`.

**For each event:**

1. Find its `memo_id` in the file (or in `data/events.csv`). Read `data/text/{memo_id}.txt`.
   The PDF in `data/raw/memos/{memo_id}.pdf` is easier on the eyes, but **copy quotes from the
   `.txt`**, since that is what the validator matches against.
2. Fill the 9 fields exactly as the guide says. Each answerable field needs a `value`,
   `"answerable": true`, and an `evidence` quote copied character for character from the
   `.txt`. If the memo doesn't state it, use `"value": "UNKNOWN"`, `"answerable": false`,
   `"evidence": null`, and say why in `notes`.
3. Leave `offsets` as `null`. The tool fills them in.

**Check as you go** (fills offsets, then validates):

```bash
uv run ov validate-gold --annotations --annotator aditya --ann-dir data/gold/human --fill-offsets
```

- Errors for events you haven't filled in yet are expected.
- "evidence not found" means the quote isn't an exact substring. Re-copy it from the `.txt`.
- "ambiguous" means the quote appears more than once. Quote a few more words.
- A **warning** means the label departs from the usual pattern for its event type. Re-read the
  memo. If the memo really says that, keep it and add a note.

You can work in any order. If time runs short, finish at least 2 events of every event type
(the type is in `data/events.csv`), and say in section 6 that the check is partial.

## 6. Compare with gold, then settle the differences

When your files validate:

```bash
uv run ov gold-check --annotator aditya
```

This prints agreement per field and lists every disagreement as
`E0xx field: aditya=<yours> gold=<gold>`. It writes `results/tables/gold_human_check.csv` with
both values and both quotes. It never edits gold. It also runs on a partial pass and lists
any unfinished files.

**Now** you may open the gold files. Go through each disagreement **together with Aayush**,
with the memo open, and decide one outcome:

| Outcome | What to do |
|---|---|
| **Gold is wrong** | Correct it (below). |
| **Memo is ambiguous** | Gold should be `UNKNOWN`. Correct it (below) with `"answerable": false`. |
| **Your label was wrong** | Change nothing in gold. Just record it. |

**To correct a gold label**, add an override to `data/gold/reconcile/{event_id}.json`. Create
the file if it doesn't exist, and keep any entries already in it:

```json
{
  "event_id": "E0xx",
  "fields": {
    "new_multiplier": {
      "choose": "custom",
      "custom": {"value": 150, "answerable": true, "evidence": "New Multiplier: 150"},
      "note": "Human check: memo states the multiplier explicitly."
    }
  }
}
```

For an `UNKNOWN` correction: `"custom": {"value": "UNKNOWN", "answerable": false, "evidence": null}`.
`data/gold/reconcile/E023.json` is a real example. Then:

```bash
uv run ov gold-merge E0xx           # rewrites data/gold/E0xx.json with the override
uv run ov validate-gold             # must say OK, 0 warnings (or explain each warning)
```

**Record every disagreement** in `data/gold/REVIEW.md`, in a new section
`## Human check (Phase 4b)`. Include who labeled and how, the agreement from `gold-check`, and
one row per disagreement:

| Event | Field | Human | Gold (before) | Outcome | Reason (quote) |
|---|---|---|---|---|---|

## 7. If any gold label changed

Questions, contexts, and counterfactual answer keys are generated from gold, so regenerate them:

```bash
uv run ov make-questions
uv run ov build-contexts --exp e1
uv run ov make-counterfactuals
uv run pytest -q
git diff --ignore-cr-at-eol --stat data/questions data/contexts data/counterfactual   # only corrected events change
```

All three reproduce the committed files exactly when gold is unchanged. On Windows,
`make-counterfactuals` writes CRLF line endings, which git normalizes, so use `--ignore-cr-at-eol` to see real
changes. Any model run that was already scored must be rescored with `ov score`. Scoring
reads gold, so this is cheap.

## 8. Done when

- [ ] 36 files in `data/gold/human/` pass `validate-gold --annotations --annotator aditya --ann-dir data/gold/human` with 0 errors. If the pass is partial, it covers every event type and REVIEW.md says so.
- [ ] `ov gold-check --annotator aditya` has run. `results/tables/gold_human_check.csv` is committed.
- [ ] Every disagreement has an outcome in `data/gold/REVIEW.md` § Human check.
- [ ] Any corrections are merged. `ov validate-gold` passes, questions and counterfactuals are regenerated, and `uv run pytest -q` is green.
- [ ] Committed on your branch and pushed. Aayush has been told the agreement number and how many gold labels changed.

Don't edit `data/gold/annotations/`, `data/text/`, `data/events.csv`, or `data/splits.json`.
You don't need `ov gold-agreement`, which compares the two model passes.

Questions: ask Aayush.
