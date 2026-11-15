# OCC research dataset collection report

## Final decision (2026-11-15)

Collection is closed with 36 events and 134 distractors. The Costco follow-up (replacing E001,
E011, E020) and the last 16 distractors were **skipped by choice**, because OCC access kept
requiring manual human verification. The Costco concentration (4 of 5 special dividends, all
well-known) is handled at analysis time:
- E2 event selection includes at most one Costco event.
- Statistics add a robustness check with the bootstrap clustered by issuer.
- The write-up lists it as a limitation.

Events with fewer than 4 linked distractors draw extra distractors from the shared pool in
Phase 7. The sections below are the collector's report as written.

## Current result

Part 1 contains 36 original events and PDFs, with all announcement dates sourced. The Costco follow-up has **not started** because its first requirement is to complete the original Part 2. E001, E011 and E020 remain present; E037-E039 have not been created. No IDs were retired or reused. data/splits.json remains byte-for-byte unchanged.

Part 2 contains **134 verified unique distractors out of 150 selected**, with **16 remaining**. OCC displayed a Cloudflare security challenge at memo 49225 on this attempt; site access stopped as instructed. No bypass or challenge solving was attempted. Seven PDFs were verified in this follow-up, including five downloaded during the prior interrupted turn. Failed or absent downloads were not indexed. Resume details are in sources/collection_state.json. selection_candidates.csv is discovery metadata; index.csv contains verified records only.

| event_type | collected | target |
|---|---:|---:|
| split_standard | 12 | 10-12 |
| split_nonstandard | 8 | 6-8 |
| split_reverse | 6 | 5-6 |
| dividend_special | 5 | 5-6 |
| dividend_ordinary | 5 | 5-6 |
| Total | 36 | 30-40 |

Distractors: same_issuer 10, same_week 60, lookalike 28, superseded 36.

## Costco follow-up status

No Costco-event rows were removed, no distractors were re-linked, and no PDFs were moved. No replacement events or replacement-event distractors were added. The four-Costco concentration remains unresolved. The required ordering prevented starting these edits before original Part 2 was finished.

All 134 indexed distractors have exactly one PDF in distractors/raw, with no unindexed PDF there and no event/distractor overlap. pdf_manifest.csv now has 170 entries. Surviving browser downloads were compared byte-for-byte; older downloads missing from Downloads were checked against hashes previously recorded in the manifest or distractor provenance notes. No PDF content was modified.

## Method and evidence

- All accepted event metadata comes from the saved PDF, except announcement dates (opened issuer press releases or SEC filings) and well_known (judgment). collection_notes.csv records those sources and qualifications.
- Dates use public announcement dates rather than board-decision dates or later SEC filing dates. For definitive split implementations following proposals, notes identify that choice. These are verified announcement dates, not a claim that every earlier proposal was exhaustively located.
- Events span 2015 through 2025. Standard splits include six household-name issuers (Starbucks, NIKE, Amazon, Tesla, Walmart, NVIDIA). The other six are less widely covered; Texas Pacific Land is not a small-cap company. The split/dividend events are distinct even where an issuer repeats. Four of five special-dividend events are Costco; issuer diversity is therefore limited.
- PDFs were downloaded using normal Chrome navigation, with roughly four-second spacing between requests plus browser/tool overhead. PDFs were copied without modification; sources/pdf_manifest.csv records SHA-256 hashes, and every saved accepted/distractor PDF was checked byte-for-byte against its browser download.
- Complete narrowed OCC exports were saved for stock split (613 listings), reverse split (1,584), cash distribution (1,881), and no adjustment (52). Revision screening matched ticker, event topic, and dates, excluding known revised events. The broad historical query showed 21,590 results but exported only 2,500; its filename explicitly identifies that cap. It must not be treated as a complete historical index.
- Original PDFs were opened with pdfplumber and full extracted text was saved for audit. Five representative event pages were also rendered and visually inspected. The extracted text may contain font-encoding replacement characters; the original PDFs retain their source appearance.
- An initial Python request received HTTP 403. Collection resumed only when normal Chrome access worked. Subsequent browser access interruptions were tool URL-verification failures; the latest stop is an actual Cloudflare human-verification challenge.

## Exclusions and classification decisions

- Apple 2020 and Tesla 2020 splits were excluded from Part 1 because later FLEX updates appear in OCC listings. Tesla's 2022 split is a separate accepted event.
- Memo 49192 (DICK'S Sporting Goods) was opened but excluded: strike prices explicitly remain unchanged, with cash added to the deliverable. This does not meet the requested strike-reduction definition.
- Memo 45971 (Caesarstone) was opened but excluded: a net special dividend falls below OCC's threshold. It is a no-adjustment example, but not an ordinary dividend. Both excluded PDFs are under sources/excluded_memos, outside the accepted event folder.
- Five ordinary-dividend events explicitly say options will not be adjusted and classify the dividend as ordinary: Sunstone, Teck, Progressive, Arch Resources, and HUYA. The site's title query "no adjustment" and narrower web searches for "cash dividend", "ordinary", and "will not be adjusted" were used. General policy memos were not counted as issuer events.
- Reverse splits with later cash-in-lieu settlement determinations were not automatically treated as amended split memos. No known correction to an accepted split decision was identified in the narrowed exports. The screening scope and the broad export cap are disclosed above.
- Distractors labeled superseded are documents explicitly marked corrected, revised, or updated. They are similar corporate-action documents, not necessarily revisions of their paired event; accepted event memos themselves were screened to avoid known revisions. The label follows the requested description of revised/amended distractors rather than asserting the downloaded revision is itself obsolete.
- Same-issuer candidates use the same underlying ticker, a different effective date, and a memo publication more than 90 days apart to avoid anticipated/final versions of one event. Lookalike candidates have tickers differing by exactly one insertion, deletion, or substitution. Same-week relationships are checked against the actual printed PDF dates, not merely listing dates. Missing kinds for individual events are not filled by inventing relationships.

## Validation

Installed uv in a temporary runtime directory. Ran `uv run --no-cache --no-sync --frozen ov check-events` against the existing environment: **OK, 36 events; verified frozen data/splits.json (8 dev)**. The no-cache/no-sync/frozen flags avoid an inaccessible sandbox cache and preserve repository dependencies and lockfiles. The checker also passed through the installed Python before the uv run. No code, configs, or tests were edited. No commits or branches were created; all repository changes are under data/.

## Human review priorities

- E007 / 38136 (Sunstone): dividend electable in cash or stock; OCC explicitly calls it ordinary and makes no adjustment.
- E014 / 43249 (HEICO 2018): announcement date comes from the company-issued Business Wire release syndicated by ADVFN; displayed publication date uses Italian month text.
- E019 / 46799 (Chesapeake): 1-for-200 reverse split leaves only cash in lieu of a half-share; cash amount was not determined in this memo.
- E023 / 48921 (GE): fractional-share cash is initially undetermined; announcement date uses the definitive implementation release.
- E035 / 56724 (HUYA): unusually large dividend is still explicitly ordinary; issuer documents explain the delayed ex-date and due-bill treatment.

## Follow-up validation

The current 36-event set passed `uv run --no-cache --no-sync --frozen ov check-events --splits <temporary folder outside repository>/splits_check.json`. A temporary split file was created; data/splits.json was not edited or deleted. Its SHA-256 remains 4535edaf0b578b7fdea7c41f2270da9ca016ae7c9ef89449feb505575f4840c9. This validates the existing set, not the pending replacement set. No commits or pushes were made.
