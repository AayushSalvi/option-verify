"""Turn memo PDFs into plain text plus a page / line / character-offset map (roadmap Phase 3).

Output per memo (source_id = memo_id = PDF file stem):
- {out_dir}/{memo_id}.txt           the text the model sees and gold evidence quotes from
- {out_dir}/{memo_id}.offsets.json  where every character came from (page, line in the PDF)

Header/footer stripping only looks at the top and bottom EDGE_LINES lines of each page:
- repeated_edge: a line containing letters whose normalized form (whitespace collapsed, case
  folded) appears at a page edge on at least max(2, ceil(MIN_PAGE_FRACTION * n_pages)) pages;
- page_number: an edge line that is only a page number ("3", "Page 2 of 3", "2/3") whose
  number is between 1 and the memo's page count.
Restricting to page edges keeps body lines that legitimately repeat (e.g. one "New Deliverable"
line per option class). Lines without letters are never treated as repeated: strike tables
("60.00 30.00") are evidence. Digits are not normalized for the same reason. On the collected
OCC memos this strips nothing (they have no running headers); it guards against memos that do.

Text format: kept lines joined with "\\n", pages joined with PAGE_SEP, one trailing "\\n".
Offsets are Python string indices into the .txt (code points).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber

EDGE_LINES = 3
MIN_PAGE_FRACTION = 0.5
PAGE_SEP = "\n\n"
REPLACEMENT_CHAR = "�"

# Typographic characters pdfplumber passes through that would break exact-substring matching.
_CHAR_FIXES = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    " ": " ",  # non-breaking space
}


def clean_line(line: str) -> str:
    for bad, good in _CHAR_FIXES.items():
        line = line.replace(bad, good)
    return line.rstrip()


PAGE_NUMBER_RE = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)
_HAS_LETTER = re.compile(r"[^\W\d_]")


def _key(line: str) -> str:
    """Normalized form for header/footer matching (whitespace collapsed, case folded)."""
    return re.sub(r"\s+", " ", line.strip()).casefold()


def read_pdf_lines(pdf_path: Path) -> list[list[str]]:
    """One list of cleaned lines per page, in reading order."""
    with pdfplumber.open(pdf_path) as pdf:
        return [[clean_line(x) for x in (p.extract_text() or "").split("\n")] for p in pdf.pages]


def _edge_indices(lines: list[str], edge: int) -> list[int]:
    nonblank = [i for i, x in enumerate(lines) if x.strip()]
    return sorted(set(nonblank[:edge] + nonblank[-edge:]))


def repeated_edge_keys(
    pages: list[list[str]], edge: int = EDGE_LINES, min_fraction: float = MIN_PAGE_FRACTION
) -> set[str]:
    """Normalized lines that recur at a page edge on enough pages to be a header/footer."""
    if len(pages) < 2:
        return set()
    need = max(2, math.ceil(min_fraction * len(pages)))
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update(
            {_key(lines[i]) for i in _edge_indices(lines, edge) if _HAS_LETTER.search(lines[i])}
        )
    return {k for k, c in counts.items() if c >= need}


def _is_page_number(line: str, n_pages: int) -> bool:
    """Only a plausible page number for this memo: "100" on a 2-page memo is data, not a page."""
    if n_pages < 2 or not PAGE_NUMBER_RE.match(line.strip()):
        return False
    return 1 <= int(re.search(r"\d+", line).group()) <= n_pages


def _strip_reason(line: str, at_edge: bool, repeated: set[str], n_pages: int) -> str | None:
    if not at_edge:
        return None
    if _is_page_number(line, n_pages):
        return "page_number"
    if _key(line) in repeated:
        return "repeated_edge"
    return None


def build_text(pages: list[list[str]], edge: int = EDGE_LINES) -> tuple[str, dict[str, Any]]:
    """Assemble the text and its offset map from per-page lines (pure function, no I/O)."""
    repeated = repeated_edge_keys(pages, edge)
    parts: list[str] = []
    pos = 0
    page_spans, line_spans, removed = [], [], []
    for pno, lines in enumerate(pages, start=1):
        edges = set(_edge_indices(lines, edge))
        kept = []
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            reason = _strip_reason(line, i in edges, repeated, len(pages))
            if reason:
                removed.append({"page": pno, "line": i, "text": line, "reason": reason})
            else:
                kept.append((i, line))
        if kept and parts:
            parts.append(PAGE_SEP)
            pos += len(PAGE_SEP)
        page_start = pos
        for j, (i, line) in enumerate(kept):
            if j:
                parts.append("\n")
                pos += 1
            line_spans.append({"page": pno, "line": i, "start": pos, "end": pos + len(line)})
            parts.append(line)
            pos += len(line)
        page_spans.append({"page": pno, "start": page_start, "end": pos})
    text = "".join(parts) + "\n"
    offsets = {
        "n_pages": len(pages),
        "n_chars": len(text),
        "pages": page_spans,
        "lines": line_spans,
        "removed": removed,
        "replacement_chars": text.count(REPLACEMENT_CHAR),
    }
    return text, offsets


def extract_memo(pdf_path: Path) -> tuple[str, dict[str, Any]]:
    """Extract one memo PDF into (text, offsets) with provenance metadata."""
    text, offsets = build_text(read_pdf_lines(pdf_path))
    meta = {
        "source_id": pdf_path.stem,
        "pdf": pdf_path.as_posix(),
        "pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "extractor": {
            "tool": "pdfplumber",
            "version": pdfplumber.__version__,
            "edge_lines": EDGE_LINES,
            "min_page_fraction": MIN_PAGE_FRACTION,
        },
    }
    return text, {**meta, **offsets}


# --------------------------------------------------------------------------- offset lookups


def load_offsets(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def page_at(offsets: dict[str, Any], index: int) -> int | None:
    """PDF page number (1-based) that the character at `index` came from, or None."""
    for span in offsets["pages"]:
        if span["start"] <= index < span["end"]:
            return span["page"]
    return None


def lines_for_span(offsets: dict[str, Any], start: int, end: int) -> list[dict[str, Any]]:
    """The PDF lines (page, line index) that a text span [start, end) overlaps."""
    return [ln for ln in offsets["lines"] if ln["start"] < end and start < ln["end"]]


# --------------------------------------------------------------------------- directories


@dataclass
class IngestReport:
    written: list[str] = field(default_factory=list)
    failures: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def ingest_dir(pdf_dir: Path, out_dir: Path) -> IngestReport:
    """Extract every PDF in pdf_dir into out_dir. Failures are reported, never skipped silently."""
    report = IngestReport()
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        report.failures.append((str(pdf_dir), "no PDFs found"))
        return report
    out_dir.mkdir(parents=True, exist_ok=True)
    for pdf in pdfs:
        try:
            text, offsets = extract_memo(pdf)
        except Exception as err:  # any parse error is reported, never raised or skipped
            report.failures.append((pdf.stem, f"{type(err).__name__}: {err}"))
            continue
        if not text.strip():
            report.failures.append((pdf.stem, "no extractable text (scanned image?)"))
            continue
        (out_dir / f"{pdf.stem}.txt").write_text(text, encoding="utf-8", newline="\n")
        (out_dir / f"{pdf.stem}.offsets.json").write_text(
            json.dumps(offsets, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        report.written.append(pdf.stem)
        if offsets["replacement_chars"]:
            n = offsets["replacement_chars"]
            report.warnings.append(f"{pdf.stem}: {n} unreadable character(s) (font encoding)")
    stems = {p.stem for p in pdfs}
    stale = sorted(p.stem for p in out_dir.glob("*.txt") if p.stem not in stems)
    if stale:
        report.warnings.append(f"{out_dir}: .txt files with no matching PDF: {stale}")
    return report
