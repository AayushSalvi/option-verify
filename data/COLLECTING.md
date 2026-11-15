# Collecting events and memos (Phase 2 checklist)

Goal: **30–40 corporate-action events**, each with its OCC information memo.
Events are the unit of analysis, so more events matter more than more questions.

## 1. How many of each type

| `event_type` | Need | What qualifies |
|---|---|---|
| `split_standard` | 10–12 | Whole-number forward splits: 2-for-1, 3-for-1, 4-for-1, 10-for-1, 20-for-1. Mix famous mega-caps with obscure tickers (E2 needs both). |
| `split_nonstandard` | 6–8 | 3-for-2, 5-for-4, etc. |
| `split_reverse` | 5–6 | 1-for-N. Cash in lieu of fractional shares is common. |
| `dividend_special` | 5–6 | Special cash dividends of at least $12.50 per contract ($0.125/share) that OCC adjusted. |
| `dividend_ordinary` | 5–6 | Negative control. Needs an OCC memo that explicitly says **no adjustment**; a missing memo doesn't count. |

## 2. Where to find them

- OCC Information Memo Search: https://infomemo.theocc.com/infomemo/search-memo
  (filter by adjustment type and date range). Respect the site's terms.
- Issuer announcement dates: SEC EDGAR 8-Ks or press releases, https://www.sec.gov/edgar/search/

## 3. What to record (one row per event in `data/events.csv`)

Every value comes from a document you opened (the memo, or the 8-K / press release).
Never fill anything in from memory.

| Column | Format | Notes |
|---|---|---|
| `event_id` | `E001`, `E002`, … | Three digits, unique. |
| `ticker` | `XYZ` | Underlying ticker as printed in the memo. |
| `issuer` | text | Company name as in the memo. Quote it if it contains a comma. |
| `event_type` | one of the 5 values above | Exact spelling. |
| `memo_id` | OCC memo number, e.g. `54262` | Also the PDF file name. One memo per event. |
| `memo_date` | `YYYY-MM-DD` | Memo issue date. |
| `announcement_date` | `YYYY-MM-DD` | Issuer announcement (EDGAR / press release). |
| `effective_date` | `YYYY-MM-DD` | Effective / ex-date from the memo. |
| `memo_url` | URL | Where the PDF came from. |
| `well_known` | `true` / `false` | Is the event famous? Decide **before** the closed-book probe and never change it. |
| `split` | leave blank | `ov check-events` assigns dev/test once and freezes it in `data/splits.json`. |

Record sources and anything unusual in `data/collection_notes.csv`
(`event_id,memo_id,pdf_url,announcement_source_url,notes`).

## 4. Files

- Save each PDF unmodified as `data/raw/memos/{memo_id}.pdf`. Memo PDFs are small and
  are committed to git, so the GPU server gets them with `git pull`.
- Never save altered memos under `data/raw/` or `data/text/` (counterfactuals live in
  `data/counterfactual/` only).

## 5. Check your work

```bash
uv run ov check-events
```

It checks columns, types, and dates, that every PDF is present and really a PDF, duplicates,
and counts per type. When it passes the first time it writes `data/splits.json` (8 dev events
covering every type, fixed seed). Commit `events.csv` and `splits.json` together, and never
regenerate the split after runs have used it.
