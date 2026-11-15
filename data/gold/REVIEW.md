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
