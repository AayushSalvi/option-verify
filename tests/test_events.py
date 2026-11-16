"""Phase 2: `ov check-events` validation and the frozen dev/test split."""

import csv
import json

import pytest
from typer.testing import CliRunner

from optionverify.cli import app
from optionverify.events import (
    EVENTS_COLUMNS,
    N_DEV,
    TYPE_TARGETS,
    assign_splits,
    check_events,
    resolve_splits,
)
from optionverify.schemas import EventType, Split

MIN_COUNTS = {t: lo for t, (lo, _) in TYPE_TARGETS.items()}  # 10+6+5+5+5 = 31 events


def make_rows(counts=None):
    counts = counts or MIN_COUNTS
    rows, i = [], 0
    for etype, n in counts.items():
        for _ in range(n):
            i += 1
            rows.append(
                {
                    "event_id": f"E{i:03d}",
                    "ticker": f"T{i}",
                    "issuer": f"Issuer {i}, Inc.",
                    "event_type": etype.value,
                    "memo_id": str(50000 + i),
                    "memo_date": "2024-05-20",
                    "announcement_date": "2024-05-01",
                    "effective_date": "2024-06-10",
                    "memo_url": f"https://example.invalid/{i}",
                    "well_known": "false",
                    "split": "",
                }
            )
    return rows


def write_dataset(tmp_path, rows, pdfs=True):
    csv_path = tmp_path / "events.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EVENTS_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    memos = tmp_path / "memos"
    memos.mkdir(exist_ok=True)
    if pdfs:
        for r in rows:
            (memos / f"{r['memo_id']}.pdf").write_bytes(b"%PDF-1.4 fake memo")
    return csv_path, memos


# --------------------------------------------------------------------------- validation


def test_valid_dataset_passes(tmp_path):
    report = check_events(*write_dataset(tmp_path, make_rows()))
    assert report.ok, report.errors
    assert len(report.events) == 31
    assert report.warnings == []


def test_missing_pdf_is_an_error(tmp_path):
    rows = make_rows()
    csv_path, memos = write_dataset(tmp_path, rows)
    (memos / f"{rows[3]['memo_id']}.pdf").unlink()
    report = check_events(csv_path, memos)
    assert any("E004" in e and "missing PDF" in e for e in report.errors)


def test_html_saved_as_pdf_is_an_error(tmp_path):
    rows = make_rows()
    csv_path, memos = write_dataset(tmp_path, rows)
    (memos / f"{rows[0]['memo_id']}.pdf").write_bytes(b"<html>Access denied</html>")
    assert any("not a PDF" in e for e in check_events(csv_path, memos).errors)


def test_bad_row_reports_line_and_event(tmp_path):
    rows = make_rows()
    rows[1]["effective_date"] = "June 10, 2024"
    rows[2]["event_type"] = "split"
    report = check_events(*write_dataset(tmp_path, rows))
    assert any(e.startswith("line 3 (E002)") and "effective_date" in e for e in report.errors)
    assert any(e.startswith("line 4 (E003)") and "event_type" in e for e in report.errors)


def test_blank_announcement_date_is_an_error(tmp_path):
    rows = make_rows()
    rows[0]["announcement_date"] = ""
    report = check_events(*write_dataset(tmp_path, rows))
    assert any("E001" in e and "announcement_date" in e for e in report.errors)


def test_header_must_match(tmp_path):
    csv_path = tmp_path / "events.csv"
    csv_path.write_text("event_id,ticker\nE001,XYZ\n", encoding="utf-8")
    report = check_events(csv_path, tmp_path)
    assert not report.ok and "header" in report.errors[0]


def test_unquoted_comma_is_caught(tmp_path):
    csv_path, memos = write_dataset(tmp_path, make_rows())
    with csv_path.open("a", encoding="utf-8") as f:
        f.write(
            "E999,XYZ,Acme, Inc.,split_standard,59999,2024-05-20,2024-05-01,"
            "2024-06-10,https://x,false,\n"
        )
    assert any("too many cells" in e for e in check_events(csv_path, memos).errors)


def test_duplicates_are_errors(tmp_path):
    rows = make_rows()
    rows[1]["event_id"] = rows[0]["event_id"]
    rows[3]["memo_id"] = rows[2]["memo_id"]
    report = check_events(*write_dataset(tmp_path, rows))
    assert any("duplicate event_id E001" in e for e in report.errors)
    assert any(f"memo_id {rows[2]['memo_id']}" in e for e in report.errors)


def test_counts_below_target_error_and_above_target_warn(tmp_path):
    counts = dict(MIN_COUNTS)
    counts[EventType.DIVIDEND_ORDINARY] = 2
    counts[EventType.SPLIT_STANDARD] = 13
    report = check_events(*write_dataset(tmp_path, make_rows(counts)))
    assert any(e.startswith("dividend_ordinary: 2 events") for e in report.errors)
    assert any(w.startswith("split_standard: 13 events") for w in report.warnings)


def test_date_order_warnings(tmp_path):
    rows = make_rows()
    rows[0]["announcement_date"] = "2024-07-01"
    report = check_events(*write_dataset(tmp_path, rows))
    assert report.ok
    assert any("E001" in w and "announcement_date" in w for w in report.warnings)


# --------------------------------------------------------------------------- splits


def _events(tmp_path, rows=None):
    report = check_events(*write_dataset(tmp_path, rows or make_rows()))
    assert report.ok, report.errors
    return report


def test_assign_splits_covers_every_type_and_is_deterministic(tmp_path):
    events = _events(tmp_path).events
    splits = assign_splits(events)
    dev = [e for e in events if splits[e.event_id] is Split.DEV]
    assert len(dev) == N_DEV
    assert {e.event_type for e in dev} == set(EventType)
    assert assign_splits(events) == splits
    assert set(splits) == {e.event_id for e in events}


def test_assign_splits_needs_every_type(tmp_path):
    counts = {t: 3 for t in EventType if t is not EventType.SPLIT_REVERSE}
    report = check_events(*write_dataset(tmp_path, make_rows(counts)))
    with pytest.raises(ValueError, match="split_reverse"):
        assign_splits(report.events)


def test_resolve_splits_writes_once_then_stays_frozen(tmp_path):
    report = _events(tmp_path)
    path = tmp_path / "splits.json"
    assert resolve_splits(report, path) is True
    first = path.read_text(encoding="utf-8")
    assert resolve_splits(report, path) is False  # verified, not rewritten
    assert path.read_text(encoding="utf-8") == first
    assert sum(v == "dev" for v in json.loads(first).values()) == N_DEV


def test_frozen_splits_reject_a_changed_event_set(tmp_path):
    path = tmp_path / "splits.json"
    resolve_splits(_events(tmp_path), path)
    rows = make_rows()
    rows.append({**rows[0], "event_id": "E099", "memo_id": "59999"})
    report = _events(tmp_path, rows)
    assert resolve_splits(report, path) is False
    assert any("frozen" in e and "E099" in e for e in report.errors)


def test_csv_split_disagreeing_with_assignment_blocks_writing(tmp_path):
    rows = make_rows()
    expected = assign_splits(_events(tmp_path, rows).events)
    flipped = "test" if expected["E001"] is Split.DEV else "dev"
    rows[0]["split"] = flipped
    report = _events(tmp_path, rows)
    path = tmp_path / "splits.json"
    assert resolve_splits(report, path) is False
    assert not path.exists()
    assert any("E001" in e for e in report.errors)


# --------------------------------------------------------------------------- CLI


def test_cli_check_events_ok_then_frozen(tmp_path):
    csv_path, memos = write_dataset(tmp_path, make_rows())
    splits = tmp_path / "splits.json"
    args = [
        "check-events",
        "--events-csv",
        str(csv_path),
        "--memos-dir",
        str(memos),
        "--splits",
        str(splits),
    ]
    first = CliRunner().invoke(app, args)
    assert first.exit_code == 0, first.output
    assert "wrote" in first.output and splits.exists()
    second = CliRunner().invoke(app, args)
    assert second.exit_code == 0 and "verified frozen" in second.output


def test_cli_check_events_fails_on_empty_list(tmp_path):
    csv_path, memos = write_dataset(tmp_path, [])
    result = CliRunner().invoke(
        app,
        [
            "check-events",
            "--events-csv",
            str(csv_path),
            "--memos-dir",
            str(memos),
            "--splits",
            str(tmp_path / "s.json"),
        ],
    )
    assert result.exit_code == 1
    assert "FAILED" in result.output
    assert not (tmp_path / "s.json").exists()
