"""Phase 3: PDF -> text + offsets, header/footer stripping, and offset round-trips."""

import json

import pytest
from typer.testing import CliRunner

from optionverify.cli import app
from optionverify.ingest.pdf_to_text import (
    PAGE_SEP,
    build_text,
    clean_line,
    extract_memo,
    ingest_dir,
    lines_for_span,
    load_offsets,
    page_at,
    repeated_edge_keys,
)
from pdf_helpers import make_pdf

HEADER = "OCC Information Memo #12345"
BODY = [
    [
        "XYZ Corp. has announced a 2-for-1 stock split.",
        "Effective Date: June 10, 2024",
        "Option Symbol: XYZ (unchanged)",
    ],
    [
        "Strike prices will be divided by 2.",
        "Adjusted strikes are rounded to $0.001.",
        "Number of Contracts: multiply by 2",
    ],
    [
        "New Deliverable Per Contract: 100 XYZ Common Shares",
        "CUSIP: 000000000",
        "Settlement: standard",
    ],
]


def three_page_memo():
    """3 pages of 9 lines: header, 3 body lines, a repeated mid-page line, 3 more, page footer."""
    pages = []
    for i, body in enumerate(BODY, start=1):
        pages.append(
            [
                HEADER,
                *body,
                "Multiplier: 100",
                f"Note {i}a",
                f"Note {i}b",
                f"Note {i}c",
                f"Page {i} of 3",
            ]
        )
    return pages


@pytest.fixture
def pdf_path(tmp_path):
    def _write(pages, name="12345"):
        path = tmp_path / f"{name}.pdf"
        path.write_bytes(make_pdf(pages))
        return path

    return _write


# --------------------------------------------------------------------------- extraction


def test_single_page_keeps_every_line(pdf_path):
    lines = ["Information Memo #99", "Effective Date: June 10, 2024", "Multiplier: 100", "1"]
    text, offsets = extract_memo(pdf_path([lines]))
    assert text == "\n".join(lines) + "\n"
    assert offsets["removed"] == [] and offsets["n_pages"] == 1


def test_headers_and_page_numbers_are_stripped(pdf_path):
    text, offsets = extract_memo(pdf_path(three_page_memo()))
    assert HEADER not in text
    assert "Page 1 of 3" not in text and "Page 3 of 3" not in text
    assert "Strike prices will be divided by 2." in text
    reasons = {(r["page"], r["text"], r["reason"]) for r in offsets["removed"]}
    assert (1, HEADER, "repeated_edge") in reasons
    assert (2, "Page 2 of 3", "page_number") in reasons
    assert len(offsets["removed"]) == 6  # one header + one page number on each of 3 pages


def test_repeated_body_lines_are_kept(pdf_path):
    text, _ = extract_memo(pdf_path(three_page_memo()))
    assert text.count("Multiplier: 100") == 3  # mid-page on every page: evidence, not a footer


def test_numeric_table_rows_at_page_edges_are_never_stripped():
    # Regression: strike tables ("old new") must survive even when rows repeat at page edges.
    pages = [
        ["Old Strike New Strike", "60.00 30.00", "intro text", "more text", "50.00 25.00"],
        ["Old Strike New Strike", "60.00 30.00", "body text", "more body", "50.00 25.00"],
    ]
    text, offsets = build_text(pages)
    assert text.count("60.00 30.00") == 2 and text.count("50.00 25.00") == 2
    assert [r["text"] for r in offsets["removed"]] == ["Old Strike New Strike"] * 2


@pytest.mark.parametrize(
    ("line", "stripped"),
    [
        ("2", True),
        ("Page 2 of 3", True),
        ("2/3", True),
        ("page 3", True),
        ("100", False),  # bigger than the page count: data, not a page number
        ("0", False),
        ("2.50", False),
    ],
)
def test_page_number_detection(line, stripped):
    # Each page ends with `line`; every other line is unique, so only page-number logic applies.
    pages = [["intro", "a", "b", "c", "d", "e", "f", line] for _ in range(3)]
    pages = [[f"{x} p{i}" if x != line else x for x in p] for i, p in enumerate(pages)]
    text, _ = build_text(pages)
    assert (line not in text.split("\n")) is stripped


def test_two_page_memo_needs_both_pages_to_strip():
    assert repeated_edge_keys([["Only here", "a"], ["b", "c"]]) == set()
    assert "same title" in repeated_edge_keys([["Same Title", "a"], ["Same title", "b"]])


def test_character_fixes_and_unreadable_characters_are_counted():
    assert clean_line("eﬀective date  ") == "effective date"
    _, offsets = build_text([["Price � 25", "ok"]])
    assert offsets["replacement_chars"] == 1


def test_pages_are_separated_and_empty_pages_add_no_separator():
    text, offsets = build_text([["a"], [], ["b"]])
    assert text == "a" + PAGE_SEP + "b\n"
    assert offsets["pages"][1]["start"] == offsets["pages"][1]["end"]  # empty page span


# --------------------------------------------------------------------------- offset round-trips


def test_every_line_offset_round_trips_to_its_text(pdf_path):
    pages = three_page_memo()
    text, offsets = extract_memo(pdf_path(pages))
    assert len(offsets["lines"]) == 3 * 9 - 6
    for ln in offsets["lines"]:
        assert text[ln["start"] : ln["end"]] == pages[ln["page"] - 1][ln["line"]]
    for span in offsets["pages"]:
        assert span["start"] <= span["end"] <= len(text)


def test_evidence_span_maps_back_to_page_and_line(pdf_path):
    pages = three_page_memo()
    text, offsets = extract_memo(pdf_path(pages))
    evidence = "Strike prices will be divided by 2."
    start = text.index(evidence)
    end = start + len(evidence)
    assert page_at(offsets, start) == 2
    hits = [(ln["page"], ln["line"]) for ln in lines_for_span(offsets, start, end)]
    assert hits == [(2, pages[1].index(evidence))]
    assert page_at(offsets, len(text) + 5) is None


# --------------------------------------------------------------------------- directories + CLI


def test_ingest_dir_writes_text_and_offsets_deterministically(tmp_path, pdf_path):
    pdf_path(three_page_memo(), "11111")
    pdf_path([["Information Memo #22222", "Multiplier: 100"]], "22222")
    out = tmp_path / "text"
    report = ingest_dir(tmp_path, out)
    assert report.ok and report.written == ["11111", "22222"]
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert set(first) == {"11111.txt", "11111.offsets.json", "22222.txt", "22222.offsets.json"}
    assert b"\r\n" not in first["11111.txt"]
    offsets = load_offsets(out / "11111.offsets.json")
    assert offsets["source_id"] == "11111" and len(offsets["pdf_sha256"]) == 64
    ingest_dir(tmp_path, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


def test_ingest_dir_reports_broken_pdfs_instead_of_skipping(tmp_path, pdf_path):
    pdf_path([["fine"]], "11111")
    (tmp_path / "22222.pdf").write_bytes(b"%PDF-1.4 truncated garbage")
    report = ingest_dir(tmp_path, tmp_path / "text")
    assert report.written == ["11111"]
    assert [stem for stem, _ in report.failures] == ["22222"]


def test_ingest_dir_flags_empty_dir_and_stale_text(tmp_path, pdf_path):
    assert not ingest_dir(tmp_path, tmp_path / "out").ok
    pdf_path([["fine"]], "11111")
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "99999.txt").write_text("old", encoding="utf-8")
    report = ingest_dir(tmp_path, out)
    assert any("99999" in w for w in report.warnings)


def test_cli_ingest(tmp_path):
    memos, dist = tmp_path / "memos", tmp_path / "dist"
    memos.mkdir()
    dist.mkdir()
    (memos / "11111.pdf").write_bytes(make_pdf(three_page_memo()))
    (dist / "22222.pdf").write_bytes(make_pdf([["Distractor memo #22222"]]))
    args = [
        "ingest",
        "--memos-dir",
        str(memos),
        "--text-dir",
        str(tmp_path / "t"),
        "--distractors-dir",
        str(dist),
        "--distractors-text-dir",
        str(tmp_path / "dt"),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "t" / "11111.txt").exists() and (tmp_path / "dt" / "22222.txt").exists()
    meta = json.loads((tmp_path / "t" / "11111.offsets.json").read_text(encoding="utf-8"))
    assert meta["n_pages"] == 3
