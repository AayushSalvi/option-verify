# OptionVerify midterm report

Main source: `option_verify_midterm_report.tex`  
Compiled output: `option_verify_midterm_report.pdf`

The PDF has **three pages of preliminary analysis and results, followed by one reference page**. It uses the supplied `acmart.cls` and `pvldb.sty` with their default 9-point, two-column body typography. The sample `main.tex`, sample PDF, proposal, class, and style files were not edited. The course report omits the optional PVLDB publication/license block and uses a compact shared author block.

## Build

From the directory containing the main source:

```text
pdflatex option_verify_midterm_report.tex
bibtex option_verify_midterm_report
pdflatex option_verify_midterm_report.tex
pdflatex option_verify_midterm_report.tex
```

For Overleaf, upload the source ZIP and select `option_verify_midterm_report.tex` as the main document, using pdfLaTeX. The ZIP includes the bibliography, the figure, and the supplied class/style/bibliography-style files. Standard LaTeX packages are required; MiKTeX installed missing template dependencies during the local build.

## Evidence and editorial decisions

- Read the project proposal (`responsible.pdf`), `results/SUMMARY.md`, the freeze and gold-review records, the failure examples, and the result CSVs. The Claude artifact URL could not be opened through the web tool; the report therefore relies on the local run artifacts.
- E1 is presented as a compact table instead of the larger four-panel figure. Its coverage, hallucination, and selective-risk confidence intervals are transcribed directly from `results/tables/e1_summary.csv` and were checked programmatically. Answerable-question accuracy is also included.
- The E3 figure is a byte-identical copy of `results/figures/e3_risk_coverage.pdf`, saved locally as `figures/option_verify_midterm_e3.pdf` so the LaTeX package is portable. The pooled table uses `e3_operating.csv`; paired contrasts use `e3_paired_vs_v0.csv`.
- E2 uses a table because the supplied plot has a ceiling at 100%. The report corrects a narrative count in `SUMMARY.md`: `e2_label_counts.csv` contains **1,440 memo-conditioned answers**, comprising 720 authentic-source and 720 altered-source answers, not 2,880. The 600 closed-book probe requests are additional. The summary and run data were not edited.
- The file named `gold_human_check.csv` records a third model annotation pass. The report does not describe it as a blind human annotation.
- The report explicitly qualifies test-informed verifier development, model-derived gold, the changed decoding settings between modes, issuer concentration, oracle contexts, and weak or ambiguous E2 closed-book priors. It does not claim that externally false source content is a document-faithfulness error, or that E2 proves an internal-memory mechanism.

External bibliography metadata was checked against the primary arXiv and ACL Anthology pages. Local compilation resolved all citations and cross-references. Rendered pages were visually inspected; there are no overfull text boxes. The remaining class warning concerns the intentionally compact shared author block, not a layout error.
