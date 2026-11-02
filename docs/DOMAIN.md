# Domain primer: OCC contract adjustments

Read this before annotating gold labels or writing `calc/contract_calc.py`.

**The memo always wins.** This file describes the usual cases. Real memos have exceptions:
rounding, cash in lieu of fractional shares, new symbols, and odd ratios. If a memo
disagrees with this file, the memo is right. If the memo is unclear, the gold value is
`UNKNOWN` with a note.

## Standard equity option contract (before any adjustment)

- Deliverable: 100 shares of the underlying.
- Multiplier: 100 (premium × 100 = dollars per contract).
- Strike: per-share price.
- Style: American.

## What changes for each event type

| Event type | Typical OCC adjustment | Common trap |
|---|---|---|
| **Standard forward split** (whole number, N-for-1: 2-for-1, 4-for-1, 10-for-1, 20-for-1) | Contracts × N, strike ÷ N. Deliverable stays 100 shares, multiplier stays 100. | Thinking the deliverable becomes 200 shares |
| **Non-standard forward split** (3-for-2, 5-for-4) | Contract count and strike unchanged. Deliverable becomes 100 × ratio shares (e.g. 150 for 3-for-2). Usually a new option symbol. | Halving or scaling the strike as if it were standard |
| **Reverse split** (1-for-N) | Contract count and strike unchanged. Deliverable becomes 100 ÷ N shares, often with cash in lieu of fractional shares. New symbol. | Multiplying the strike by N |
| **Special cash dividend** | Strike reduced by the dividend amount per share, when the dividend is at least $12.50 per contract ($0.125 per share). Deliverable and multiplier unchanged. | Missing the threshold, or reducing the strike for an ordinary dividend |
| **Ordinary cash dividend** | Normally no adjustment (OCC policy, memo 54262). It's already priced into the forward. | Inventing a strike reduction. **This is our negative control.** |

## Fields we label (the "atomic terms")

| Field | Type | Example |
|---|---|---|
| `adjustment_ratio` | string | `"2-for-1"`, `"3-for-2"`, `"1-for-10"` |
| `new_deliverable_shares` | number | `100`, `150`, `10` |
| `cash_in_lieu` | bool or `UNKNOWN` | `true` |
| `strike_changes` | bool | `true` for standard splits, `false` for non-standard |
| `strike_divisor_or_reduction` | string | `"divide by 2"`, `"reduce by 1.50"`, `"none"` |
| `new_multiplier` | number | `100` |
| `contracts_per_original` | number | `2` for 2-for-1, `1` for 3-for-2 |
| `new_option_symbol` | string or `UNKNOWN` | `"XYZ1"` |
| `effective_date` | date (YYYY-MM-DD) | `2024-06-10` |

## Derived questions (computed by code, never by an LLM)

- **New strike.** Given an original strike, apply the memo's rule.
  - Standard split: `round(K / N, memo_precision)`.
  - Special dividend: `K - D`.
  - Rounding precision comes from the memo. If the memo doesn't state it, use 3 decimals
    and note it.
- **Contracts after adjustment.** `original_contracts × contracts_per_original`.
- **Shares delivered per contract.** `new_deliverable_shares`.
- **Total shares controlled by a position.** `contracts × deliverable_shares`. Before and
  after a pure split, the economic exposure in share terms should be consistent. Use this
  as a sanity test in `tests/test_calc.py`.

## Where to get memos

- OCC Information Memo Search: https://infomemo.theocc.com/infomemo/search-memo
- Filter by adjustment type and date range.
- Record per memo:
  - memo number
  - issue date
  - ticker
  - event type
  - URL
- Download PDFs manually if automated download is blocked. Respect the site's terms.

Issuer announcement dates come from SEC EDGAR 8-Ks or press releases:
https://www.sec.gov/edgar/search/
