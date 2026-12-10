# Repository structure

```
optionverify/
├── CLAUDE.md                  # entry point for Claude Code: rules + pointers
├── README.md                  # short human-facing overview + setup
├── pyproject.toml             # uv project; console script `ov = optionverify.cli:app`
├── .gitignore                 # data/raw/, runs/, .venv/, __pycache__/, *.pdf
├── docs/
│   ├── PROJECT.md  DOMAIN.md  DATA.md  EXPERIMENTS.md  EVALUATION.md  STRUCTURE.md  ROADMAP.md
├── configs/
│   ├── models.yaml            # endpoints, model names, decoding per mode
│   ├── e1.yaml  e2.yaml  e3.yaml  e4.yaml
├── prompts/
│   ├── answer_system.txt  answer_user.j2  closed_book_system.txt
│   └── e4_direct.txt  e4_cautious.txt  e4_quote_first.txt
├── data/                      # see docs/DATA.md for the full layout
├── src/optionverify/
│   ├── __init__.py
│   ├── cli.py                 # Typer app: ingest, validate-gold, gold-agreement, make-questions,
│   │                          #   build-contexts, run, score, verify, analyze
│   ├── schemas.py             # pydantic: Event, FieldGold, EventGold, Question, Answer,
│   │                          #   ContextItem, ModelOutput, ScoredAnswer, CounterfactualVariant
│   ├── config.py              # load YAML -> pydantic config, config hash
│   ├── ingest/
│   │   └── pdf_to_text.py     # pdfplumber -> text + offsets, header/footer stripping
│   ├── gold/
│   │   ├── validate.py        # schema + "evidence is exact substring" checks
│   │   └── agreement.py       # per-field agreement between annotators
│   ├── calc/
│   │   └── contract_calc.py   # deterministic derived answers (new strike, contracts, shares)
│   ├── questions/
│   │   ├── templates.py       # templates + paraphrases per field/qtype
│   │   └── generate.py        # writes questions.jsonl + answers.jsonl
│   ├── contexts/
│   │   ├── build.py           # none / correct / correct+4 contexts, balanced positions
│   │   └── bm25.py            # end-to-end retrieval for the E1 add-on
│   ├── counterfactual/
│   │   └── perturb.py         # consistent field edits -> data/counterfactual/
│   ├── ask.py                 # `ov ask` demo: BM25 -> answer -> V2 -> citation
│   ├── agent/verify.py        # V0/V1/V2 applied afterwards to a `--verifier v0` agent run
│   ├── mcpserver/server.py    # MCP server: memo search, calculator, V1/V2 checks as tools
│   ├── faitheval/
│   │   ├── data.py            # fetch + seeded subset; items and answer key in separate files
│   │   ├── score.py           # labels in E1 terms (follows context / abstains)
│   │   └── report.py          # tables with item-clustered CIs
│   ├── v3/
│   │   └── minicheck.py       # V3 MiniCheck scores on cached E1 answers (outside frozen verify/)
│   ├── inference/
│   │   ├── client.py          # OpenAI client to vLLM, thinking toggle, cache by request hash
│   │   └── run.py             # expand config into request grid, batch, write raw.jsonl
│   ├── parsing/
│   │   └── parse_output.py    # JSON extraction + value normalization
│   ├── scoring/
│   │   ├── quote_match.py     # rapidfuzz support check
│   │   └── score.py           # correctness + support labels (ONLY module that reads gold)
│   ├── verify/
│   │   ├── quote_check.py     # V1
│   │   ├── typed_verifier.py  # V2: memo -> typed fields -> compare
│   │   └── minicheck.py       # V3 (optional)
│   └── analysis/
│       ├── bootstrap.py       # event-clustered bootstrap, paired differences
│       ├── metrics.py         # coverage, risk, adoption, etc.
│       ├── risk_coverage.py
│       ├── e1_report.py  e2_report.py  e3_report.py  e4_report.py   # per-experiment tables + figure
│       ├── breakdowns.py      # per-event-type tables for E1 and E3 (exploratory)
│       ├── bm25_report.py     # E1 BM25 add-on: recall@5, retrieval misses vs. generation errors
│       └── v3_report.py       # V3 dev calibration, V3 next to V0/V1/V2 on test
│       └── plots.py
├── tests/
│   ├── fixtures/              # 2–3 tiny fake memos, gold, questions, model outputs
│   ├── test_ingest.py  test_gold.py  test_calc.py  test_questions.py  test_contexts.py
│   ├── test_parse.py  test_score.py  test_verify.py  test_perturb.py  test_bootstrap.py
│   └── test_no_gold_leak.py   # asserts inference/ and verify/ never import scoring/ or read gold paths
├── runs/                      # gitignored: runs/{exp}/{run_id}/{raw.jsonl, parsed.jsonl, scored.parquet, config.yaml}
└── results/
    ├── tables/  figures/  failures/
```

## Data flow

```
PDFs ──ingest──▶ text + offsets ──(humans)──▶ gold/*.json
                                  │
                     make-questions ─▶ questions.jsonl  +  answers.jsonl (gold, scoring only)
                                  │
            build-contexts (none / correct / correct+4 / counterfactual)
                                  │
                  run (vLLM, think on/off, seeds) ─▶ raw.jsonl
                                  │
                       parse ─▶ parsed.jsonl
                     │                          │
           verify (E3, no gold)            score (reads gold)
                     └──────────▶ scored.parquet ─▶ analyze ─▶ tables, figures
```

## Config example (`configs/e1.yaml`)

```yaml
experiment: e1
split: dev                      # change to test only after freeze
models: [qwen3-8b, qwen3-32b]   # keys into configs/models.yaml
thinking: [false, true]
evidence: [none, correct, correct+4]
n_distractors: 4
seeds: [0, 1, 2]
prompt_system: prompts/answer_system.txt
prompt_user: prompts/answer_user.j2
closed_book_system: prompts/closed_book_system.txt
concurrency: 32
```

## `configs/models.yaml`

```yaml
qwen3-8b:
  name: Qwen/Qwen3-8B
  base_url: http://GPU_HOST:8000/v1
qwen3-32b:
  name: Qwen/Qwen3-32B
  base_url: http://GPU_HOST:8001/v1
decoding:
  think_off: {temperature: 0.7, top_p: 0.8, top_k: 20, max_tokens: 1024}
  think_on:  {temperature: 0.6, top_p: 0.95, top_k: 20, max_tokens: 8192}
```
