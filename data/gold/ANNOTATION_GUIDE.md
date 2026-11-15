# Gold annotation guide (Phase 4)

You label 9 contract terms per event, **from the event's memo text only**:
`data/text/{memo_id}.txt` (the exact text the model will see). Never use memory, other
documents, or arithmetic beyond what a field below explicitly allows.

**The memo always wins.** If the memo does not state a field, or states it ambiguously, the
answer is `UNKNOWN` with `answerable: false` and a short reason in `notes`. A blank is far better
than a plausible guess: these labels are the answer key for a study of AI hallucination.

## The file

Each annotator fills `data/gold/annotations/{event_id}.{annotator}.json` (created by
`ov gold-template all --annotator <name>`). For every field:

```json
"new_deliverable_shares": {
  "value": 150,
  "answerable": true,
  "evidence": "Per Contract: 150 ABCD Industries Corp. Common Shares",
  "offsets": null
}
```

- `answerable: true`: give `value` and `evidence`. `evidence` is copied **character for character**
  from the memo text, including punctuation, capitalization, curly quotes, and dashes. It may
  span a line break; write that as `\n` in JSON. Quote enough text to be unique in the memo.
- `answerable: false`: `"value": "UNKNOWN"`, `"evidence": null`, `"offsets": null`.
- Leave `offsets` as `null`; the tool fills them in from your quote.
- Use `notes` (one string per file) for anything unusual: why a field is UNKNOWN, ambiguity, etc.
- Leave `event_id`, `ticker`, `event_type`, `memo_id`, `annotators`, and `reconciled` as they are.

Check your work (fills offsets, then validates every file of yours):
`ov validate-gold --annotations --annotator <name> --fill-offsets`

## The 9 fields

| Field | Type | Where it usually is | Value |
|---|---|---|---|
| `adjustment_ratio` | string | First paragraph or subject: "announced a 10 for 1 stock split", "1-for-200 reverse stock split" | `"A-for-B"` exactly as the split ratio, e.g. `"10-for-1"`, `"3-for-2"`, `"1-for-200"`. Dividends have no ratio: `UNKNOWN`. |
| `new_deliverable_shares` | number | "New Deliverable Per Contract: 100 ... Common Shares" | Number of underlying shares one adjusted contract delivers. If it is shares plus cash in lieu (e.g. "1) 12 (New) ... Shares 2) Cash in lieu of 0.5 ..."), give the stated share count (12). If it is cash only, or not stated, use `UNKNOWN` and explain in notes. |
| `cash_in_lieu` | true/false | "Cash will be paid in lieu of fractional ... shares" | `true` if the memo says cash is paid in lieu of fractional shares; `false` only if it explicitly says no cash in lieu; otherwise `UNKNOWN`. |
| `strike_changes` | true/false | "Strike Divisor: 10.00", "Strike prices will be reduced by $X", "WILL NOT BE ADJUSTED" | `true` if strike prices change; `false` if the memo shows they don't (strike divisor 1, "no change", no adjustment). |
| `strike_divisor_or_reduction` | string | Same lines as above | `"divide by N"` (from "Strike Divisor: N", N not 1), `"reduce by X"` (dollar amount per share), or `"none"` (unchanged). Write numbers plainly: `"divide by 10"`, `"reduce by 1.5"`. |
| `new_multiplier` | number | "New Multiplier: 100 (e.g., ...)" | The number, e.g. `100`. |
| `contracts_per_original` | number | "Contract Multiplier: 10.00", "Number of Contracts: No change" | Adjusted contracts per original contract: the Contract Multiplier value, or `1` if the memo says the number of contracts doesn't change. |
| `new_option_symbol` | string | "Option Symbol: CHK changes to CHK1", "NVDA remains NVDA" | The symbol of the main (standard) option class after the event. If several classes are listed (NVDA/1NVDA/2NVDA), use the one matching the ticker. |
| `effective_date` | date | "Effective Date: June 10, 2024" | ISO `YYYY-MM-DD`. If the memo has no "Effective Date" line, use the ex-date / ex-distribution date it states, and say so in notes. |

## Event-type reminders (typical cases; the memo still wins)

- **Standard split (N-for-1):** contracts × N, strike ÷ N, deliverable stays 100, multiplier 100.
- **Non-standard split (3-for-2):** contracts unchanged; strike ÷ ratio ("Strike Divisor: 1.5");
  deliverable **and** multiplier 100 × ratio (150 and 150). This is what every 2015-2025 memo in
  our set says; older descriptions claiming "strike unchanged" are outdated.
- **Reverse split (1-for-N):** contracts and strike unchanged; deliverable 100 ÷ N, often with cash in lieu; new symbol.
- **Special dividend:** strike reduced by the dividend amount; deliverable and multiplier unchanged.
- **Ordinary dividend (no adjustment):** nothing changes. "Options will not be adjusted" supports
  `strike_changes: false`, strike rule `"none"`, and `contracts_per_original: 1` (before/after
  facts). Values that need outside knowledge (deliverable 100, multiplier 100) are `UNKNOWN`
  unless the memo states them.

The validator warns when a label departs from these patterns. A warning is a prompt to re-read
the memo, not an error: if the memo really says something unusual, keep it and add a note.

## Independence

Two annotators label every event without seeing each other's files. Don't open other
annotators' files in `data/gold/annotations/`. Disagreements are settled afterwards by a person,
field by field, in `data/gold/reconcile/{event_id}.json`.
