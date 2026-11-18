# Gold label review record (Phase 4)

## Protocol
- **Two independent annotation passes**, by two different LLMs run as separate agents
  (`opus`: Claude Opus 5.5; `fable`: Claude Fable 5.1). Each labeled all 36 events from the
  memo text only (`data/text/{memo_id}.txt`), following `ANNOTATION_GUIDE.md`, without access
  to the other's files.
- **Every answerable label carries an exact quote from the memo.** `ov validate-gold` rejects
  any quote that is not a character-exact substring at its offsets, so no value can be
  unsupported by the memo text.
- **A human reviewer (the project author)** resolved every disagreement and every
  guide-level question, and spot-checked a random sample of agreed labels.
- Limitation for the write-up: the annotators are LLMs and the reviewer is not a finance
  specialist. The exact-quote requirement and human review of every disagreement mitigate
  this, but they don't remove it.

## Agreement (`results/tables/gold_agreement.csv`)
- 98.5% raw agreement over 324 field labels (36 events × 9 fields).
- 100% on 8 of the 9 fields. `contracts_per_original` was 86.1%: 5 disagreements, all on
  "no adjustment" ordinary dividends.
- Both passes validated with 0 errors and 0 warnings.

## Decisions (recorded in `reconcile/*.json` and in each event's `notes`)
1. **Ordinary dividends E007, E013, E021, E027, E035: `contracts_per_original` = 1 (opus).**
   "Options will not be adjusted" fixes the before/after contract count at 1, the same basis
   both annotators used for `strike_changes: false`.
2. **E023 GE: `new_deliverable_shares` = 12 (override of an agreed UNKNOWN).** The memo states
   "1) 12 (New) ... Common Shares 2) Cash in lieu of 0.5 fractional GE Shares"; the share count
   is explicit. The guide was updated to match. E019 CHK (cash only) stays UNKNOWN.
3. **Guide correction (non-standard splits).** Both annotators independently found that every
   2015-2025 OCC memo in the set divides the strike by the ratio and sets deliverable *and*
   multiplier to 100 × ratio (3-for-2: divisor 1.5, 150, 150). The earlier design note said the
   strike is unchanged. The memos win; the guide and validator patterns were corrected.

## Spot-check of agreed labels
Ten agreed answerable labels were drawn at random (seed 261, out of 263) and checked against
their quotes. All 10 were confirmed correct:
SBUX strike rule, RAD effective date, EXPO symbol, SBUX deliverable, PGR / HUYA / ARCH
strike_changes, COST multiplier, AMZN strike rule, ACMR ratio.

## Human check (Phase 4b)

**Who labeled, and how.** Annotator `aditya-ai`: GPT-6.2-Astra at high reasoning effort, a different family from the
two earlier passes (`opus`, `fable`), run in a separate session. It labeled all 36 events blind,
following `docs/PHASE4_HANDOFF.md`. Its working directory held only the memos
(`data/text/`, `data/raw/memos/`), `data/events.csv`, `data/gold/ANNOTATION_GUIDE.md`, `docs/` and
the code. It held no final gold, no earlier annotation passes, no `reconcile/` or `REVIEW.md`, no
answer files and no git history. All 36 files passed
`ov validate-gold --annotations --annotator aditya-ai --ann-dir data/gold/human` with 0 errors
and 0 warnings. The labels are in `data/gold/human/`.

**This is not a human annotation.** It is a third model pass. It does not remove the limitation
that the gold labels come from models and a non-specialist review; it cross-checks them. A person
has not yet labeled any event blind.

**Result (`ov gold-check --annotator aditya-ai`, `results/tables/gold_human_check.csv`).**
324 of 324 field values agree with gold (100.0%) across 36 events; every one of the 9 fields is
at 100.0%. That includes the 55 fields both sides marked UNKNOWN (`cash_in_lieu` 34,
`adjustment_ratio` 10, `new_deliverable_shares` 6, `new_multiplier` 5).

| Event | Field | Human | Gold (before) | Outcome | Reason (quote) |
|---|---|---|---|---|---|
| (none) | | | | | No disagreement. No gold label was changed. |

**Evidence quotes.** `gold-check` compares values, not quotes. For 42 of the 324 labels the two
quotes are worded differently while the value is the same. Most differ by a few words (for
example "has announced a 3 for 2 stock split" against "announced a 3 for 2 stock split"). Some
cite a different line for the same conclusion (E007 `strike_changes`: "NO CONTRACT ADJUSTMENT
FOR THE SHO DIVIDEND" against "WILL NOT BE ADJUSTED"). These were not reviewed one by one.

**Caveat.** Agreement with gold is not proof of correctness. Gold was reconciled from two model
passes, and a third model reading the same memos can share their mistakes.

Because no gold label changed, questions, contexts and counterfactuals were not regenerated and
no scored run needs rescoring.
