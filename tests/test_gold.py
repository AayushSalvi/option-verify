"""Phase 4: gold templates, validation, agreement, reconciliation, and merge."""

import copy
import csv
import json
import shutil

import pytest
from typer.testing import CliRunner

from conftest import FIXTURES, read_json
from optionverify.cli import app
from optionverify.gold.agreement import compare, load_annotations, write_csv, write_reconcile_files
from optionverify.gold.merge import MergeError, make_template, merge_event
from optionverify.gold.validate import (
    consistency_warnings,
    fill_offsets,
    find_all,
    validate_gold,
)
from optionverify.schemas import UNKNOWN, EventGold, FieldName, canonical_field_value

# --------------------------------------------------------------------------- workspace


@pytest.fixture
def ws(tmp_path):
    """A small project tree: events.csv, memo text, empty gold folder (fixtures E901, E902)."""
    shutil.copy(FIXTURES / "events.csv", tmp_path / "events.csv")
    shutil.copytree(FIXTURES / "text", tmp_path / "text")
    (tmp_path / "gold" / "annotations").mkdir(parents=True)
    return tmp_path


def annotation(event_id, annotator, drop_offsets=True, **value_changes):
    """A fixture gold record turned into one annotator's draft."""
    raw = read_json(FIXTURES / "gold" / f"{event_id}.json")
    raw["annotators"], raw["reconciled"], raw["notes"] = [annotator], False, ""
    for fg in raw["fields"].values():
        if drop_offsets:
            fg["offsets"] = None
    for name, value in value_changes.items():
        raw["fields"][name]["value"] = value
    return raw


def save(ws, raw):
    name = f"{raw['event_id']}.{raw['annotators'][0]}.json"
    (ws / "gold" / "annotations" / name).write_text(json.dumps(raw), encoding="utf-8")


def final_gold(event_id):
    raw = read_json(FIXTURES / "gold" / f"{event_id}.json")
    raw["annotators"] = ["A", "B"]
    return raw


def run_validate(ws, **kw):
    return validate_gold(ws / "gold", ws / "events.csv", ws / "text", **kw)


# --------------------------------------------------------------------------- templates


def test_template_is_blank_with_metadata(ws):
    from optionverify.gold.validate import load_event_index

    events, _ = load_event_index(ws / "events.csv")
    t = make_template(events["E902"], "opus")
    assert (t["ticker"], t["event_type"], t["memo_id"]) == ("ABCD", "split_nonstandard", "F0002")
    assert set(t["fields"]) == {f.value for f in FieldName}
    assert all(
        v == {"value": None, "answerable": None, "evidence": None, "offsets": None}
        for v in t["fields"].values()
    )
    assert t["annotators"] == ["opus"] and t["reconciled"] is False


# --------------------------------------------------------------------------- offsets + evidence


def test_fill_offsets_finds_unique_quotes():
    text = (FIXTURES / "text" / "F0001.txt").read_text(encoding="utf-8")
    raw = annotation("E901", "A")
    assert fill_offsets(raw, text) == []
    for fg in raw["fields"].values():
        if fg["answerable"]:
            s, e = fg["offsets"]
            assert text[s:e] == fg["evidence"]


def test_fill_offsets_reports_missing_and_ambiguous_quotes():
    text = (FIXTURES / "text" / "F0001.txt").read_text(encoding="utf-8")
    raw = annotation("E901", "A")
    raw["fields"]["new_multiplier"]["evidence"] = "Multiplier: 1000"
    raw["fields"]["new_option_symbol"]["evidence"] = "XYZ"
    problems = fill_offsets(raw, text)
    assert any("new_multiplier" in p and "not an exact substring" in p for p in problems)
    assert any("new_option_symbol" in p and "times" in p for p in problems)
    assert len(find_all("aaa", "aa")) == 2  # overlapping matches count


# --------------------------------------------------------------------------- validation


def test_valid_final_gold_passes(ws):
    for eid in ("E901", "E902"):
        (ws / "gold" / f"{eid}.json").write_text(json.dumps(final_gold(eid)), encoding="utf-8")
    report = run_validate(ws)
    assert report.ok, report.errors
    assert report.checked == ["E901.json", "E902.json"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda g: g["fields"]["new_multiplier"].update(evidence="Multiplier: 1000"),
            "not in the memo text",
        ),
        (lambda g: g["fields"]["new_multiplier"].update(offsets=[0, 15]), "point elsewhere"),
        (lambda g: g.update(ticker="XYZQ"), "ticker"),
        (lambda g: g.update(reconciled=False), "reconciled"),
        (lambda g: g.update(annotators=["A"]), "at least 2 annotators"),
        (lambda g: g["fields"].pop("cash_in_lieu"), "missing fields"),
    ],
)
def test_bad_final_gold_is_rejected(ws, mutate, message):
    g = final_gold("E901")
    mutate(g)
    (ws / "gold" / "E901.json").write_text(json.dumps(g), encoding="utf-8")
    (ws / "gold" / "E902.json").write_text(json.dumps(final_gold("E902")), encoding="utf-8")
    report = run_validate(ws)
    assert any(message in e for e in report.errors), report.errors


def test_every_event_needs_final_gold(ws):
    (ws / "gold" / "E901.json").write_text(json.dumps(final_gold("E901")), encoding="utf-8")
    assert any("E902" in e for e in run_validate(ws).errors)


def test_annotation_validation_fills_offsets_and_checks_completeness(ws):
    save(ws, annotation("E901", "opus"))
    report = run_validate(ws, annotations=True, annotator="opus", fill=True)
    assert any("annotator 'opus'" in e and "E902" in e for e in report.errors)  # E902 not done yet
    saved = json.loads((ws / "gold/annotations/E901.opus.json").read_text(encoding="utf-8"))
    assert saved["fields"]["new_multiplier"]["offsets"] is not None
    save(ws, annotation("E902", "opus"))
    assert run_validate(ws, annotations=True, annotator="opus", fill=True).ok


def test_blank_template_fails_validation(ws):
    from optionverify.gold.validate import load_event_index

    events, _ = load_event_index(ws / "events.csv")
    (ws / "gold/annotations/E901.A.json").write_text(
        json.dumps(make_template(events["E901"], "A")), encoding="utf-8"
    )
    assert not run_validate(ws, annotations=True).ok


def test_consistency_warnings_flag_unusual_labels():
    g = final_gold("E901")
    assert consistency_warnings(EventGold.model_validate(g)) == []
    g["fields"]["strike_changes"]["value"] = False
    w = consistency_warnings(EventGold.model_validate(g))
    assert any("strike usually changes" in x for x in w)
    assert any("contradicts strike rule" in x for x in w)


def test_nonstandard_split_pattern_matches_real_occ_memos():
    # Real 2015-2025 memos: 3-for-2 -> strike divisor 1.5, deliverable 150, multiplier 150.
    g = final_gold("E902")
    f = g["fields"]
    f["strike_changes"]["value"] = True
    f["strike_divisor_or_reduction"]["value"] = "divide by 1.50"
    f["new_multiplier"]["value"] = 150
    assert consistency_warnings(EventGold.model_validate(g)) == []
    # The (fictional) fixture memo uses the old convention: flagged, but only as warnings.
    w = consistency_warnings(EventGold.model_validate(final_gold("E902")))
    assert any("strike usually changes" in x for x in w)
    assert any("multiplier usually equals 100 x ratio" in x for x in w)


# --------------------------------------------------------------------------- canonical values


@pytest.mark.parametrize(
    ("field", "raw", "canon"),
    [
        ("adjustment_ratio", "10.00 for 1", "10-for-1"),
        ("adjustment_ratio", "3-for-2", "3-for-2"),
        ("strike_divisor_or_reduction", "Divide by 10.00", "divide by 10"),
        ("strike_divisor_or_reduction", "reduce by $1.50", "reduce by 1.5"),
        ("strike_divisor_or_reduction", "divide by 1", "none"),
        ("new_deliverable_shares", 150.0, 150),
        ("new_deliverable_shares", 0.5, 0.5),
        ("new_option_symbol", " chk1 ", "CHK1"),
        ("cash_in_lieu", True, True),
        ("effective_date", UNKNOWN, UNKNOWN),
    ],
)
def test_canonical_values(field, raw, canon):
    out = canonical_field_value(FieldName(field), raw)
    assert out == canon and type(out) is type(canon)


# --------------------------------------------------------------------------- agreement + merge


def two_annotators(ws, **b_changes):
    for eid in ("E901", "E902"):
        save(ws, annotation(eid, "A", drop_offsets=False))
        save(ws, annotation(eid, "B", drop_offsets=False, **(b_changes if eid == "E901" else {})))
    annotations, errors = load_annotations(ws / "gold" / "annotations")
    assert errors == []
    return annotations


def test_agreement_counts_and_csv(ws):
    # "divide by 2.00" vs "divide by 2" is the same answer; 10 vs 100 is not.
    annotations = two_annotators(
        ws, new_multiplier=10, strike_divisor_or_reduction="divide by 2.00"
    )
    report = compare(annotations)
    assert len(report.rows) == 18
    disagreements = [(r["event_id"], r["field"]) for r in report.disagreements]
    assert disagreements == [("E901", "new_multiplier")]
    assert report.rate("new_multiplier") == 0.5
    write_csv(report, ws / "agreement.csv")
    rows = list(csv.DictReader(open(ws / "agreement.csv", encoding="utf-8")))
    assert len(rows) == 18 and rows[0]["value_a"] == '"2-for-1"'


def test_reconcile_files_list_disagreements_and_keep_choices(ws):
    annotations = two_annotators(ws, new_multiplier=10)
    report = compare(annotations)
    out = ws / "gold" / "reconcile"
    [path] = write_reconcile_files(report, annotations, out)
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert list(rec["fields"]) == ["new_multiplier"]
    assert rec["fields"]["new_multiplier"]["answers"]["B"]["value"] == 10
    rec["fields"]["new_multiplier"].update(choose="A", note="memo says 100")
    path.write_text(json.dumps(rec), encoding="utf-8")
    write_reconcile_files(report, annotations, out)
    again = json.loads(path.read_text(encoding="utf-8"))
    assert again["fields"]["new_multiplier"]["choose"] == "A"


def test_merge_requires_resolution_then_produces_valid_gold(ws):
    annotations = two_annotators(ws, new_multiplier=10)
    text = (ws / "text" / "F0001.txt").read_text(encoding="utf-8")
    with pytest.raises(MergeError, match="new_multiplier"):
        merge_event(annotations["E901"], None, text)
    gold = merge_event(
        annotations["E901"],
        {"fields": {"new_multiplier": {"choose": "A", "note": "memo says 100"}}},
        text,
    )
    assert gold.fields[FieldName.NEW_MULTIPLIER].value == 100
    assert gold.reconciled and gold.annotators == ["A", "B"]
    assert "memo says 100" in gold.notes


def test_human_override_of_an_agreed_field(ws):
    annotations = two_annotators(ws)  # A and B agree on everything
    text = (ws / "text" / "F0001.txt").read_text(encoding="utf-8")
    override = {
        "fields": {
            "cash_in_lieu": {
                "choose": "custom",
                "note": "reviewer decision",
                "custom": {"value": UNKNOWN, "answerable": False},
            }
        }
    }
    gold = merge_event(annotations["E901"], override, text)
    assert "cash_in_lieu: overrode agreed answer with custom" in gold.notes
    # Re-running the agreement keeps an override on a field that has no disagreement.
    out = ws / "gold" / "reconcile"
    out.mkdir()
    (out / "E901.json").write_text(json.dumps(override), encoding="utf-8")
    annotations = two_annotators(ws, new_multiplier=10)
    write_reconcile_files(compare(annotations), annotations, out)
    kept = json.loads((out / "E901.json").read_text(encoding="utf-8"))["fields"]
    assert set(kept) == {"new_multiplier", "cash_in_lieu"}


def test_merge_custom_answer_gets_offsets(ws):
    annotations = two_annotators(ws, new_multiplier=10)
    text = (ws / "text" / "F0001.txt").read_text(encoding="utf-8")
    custom = {"value": 100, "answerable": True, "evidence": "Multiplier: 100 (e.g."}
    gold = merge_event(
        annotations["E901"],
        {"fields": {"new_multiplier": {"choose": "custom", "custom": custom}}},
        text,
    )
    s, e = gold.fields[FieldName.NEW_MULTIPLIER].offsets
    assert text[s:e] == "Multiplier: 100 (e.g."


def test_merge_writes_canonical_values(ws):
    annotations = two_annotators(ws)
    a = copy.deepcopy(annotations["E901"])
    raw = a["A"].model_dump()
    raw["fields"]["strike_divisor_or_reduction"]["value"] = "Divide by 2.00"
    a["A"] = EventGold.model_validate(raw)
    raw_b = a["B"].model_dump()
    raw_b["fields"]["strike_divisor_or_reduction"]["value"] = "divide by 2"
    a["B"] = EventGold.model_validate(raw_b)
    text = (ws / "text" / "F0001.txt").read_text(encoding="utf-8")
    gold = merge_event(a, None, text)
    assert gold.fields[FieldName.STRIKE_DIVISOR_OR_REDUCTION].value == "divide by 2"


# --------------------------------------------------------------------------- CLI end to end


def test_cli_gold_workflow(ws):
    r = CliRunner()
    paths = ["--events-csv", str(ws / "events.csv"), "--gold-dir", str(ws / "gold")]
    out = r.invoke(app, ["gold-template", "all", "--annotator", "A", *paths])
    assert out.exit_code == 0 and (ws / "gold/annotations/E902.A.json").exists()
    # Annotators fill their files (here: from the fixture gold, offsets left for the tool).
    for eid in ("E901", "E902"):
        save(ws, annotation(eid, "A"))
        save(ws, annotation(eid, "B", **({"new_multiplier": 10} if eid == "E901" else {})))
    text = ["--text-dir", str(ws / "text")]
    for who in ("A", "B"):
        out = r.invoke(
            app,
            ["validate-gold", "--annotations", "--annotator", who, "--fill-offsets", *paths, *text],
        )
        assert out.exit_code == 0, out.output
    table = ws / "agreement.csv"
    out = r.invoke(app, ["gold-agreement", "--gold-dir", str(ws / "gold"), "--table", str(table)])
    assert out.exit_code == 0 and "1 disagreement(s)" in out.output and table.exists()
    out = r.invoke(app, ["gold-merge", "all", *paths, *text])
    assert out.exit_code == 1 and "unresolved" in out.output
    rec_path = ws / "gold/reconcile/E901.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["fields"]["new_multiplier"]["choose"] = "A"
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    out = r.invoke(app, ["gold-merge", "all", *paths, *text])
    assert out.exit_code == 0, out.output
    out = r.invoke(app, ["validate-gold", *paths, *text])
    assert out.exit_code == 0, out.output


# --------------------------------------------------------------------------- human check


def save_human(ws, raw):
    folder = ws / "gold" / "human"
    folder.mkdir(exist_ok=True)
    name = f"{raw['event_id']}.{raw['annotators'][0]}.json"
    (folder / name).write_text(json.dumps(raw), encoding="utf-8")


def write_final_gold(ws):
    for eid in ("E901", "E902"):
        (ws / "gold" / f"{eid}.json").write_text(json.dumps(final_gold(eid)), encoding="utf-8")


def test_check_annotations_skip_unfinished_files(ws):
    from optionverify.gold.agreement import load_check_annotations
    from optionverify.gold.validate import load_event_index

    events, _ = load_event_index(ws / "events.csv")
    save_human(ws, annotation("E901", "h", drop_offsets=False))
    save_human(ws, make_template(events["E902"], "h"))  # still blank
    save_human(ws, annotation("E901", "other", drop_offsets=False))  # someone else's file
    ready, not_ready = load_check_annotations(
        ws / "gold" / "human", "h", ws / "events.csv", ws / "text"
    )
    assert list(ready) == ["E901"]
    assert list(not_ready) == ["E902"] and not_ready["E902"]


def test_compare_to_gold_counts_disagreements_and_skips_missing_events(ws):
    from optionverify.gold.agreement import compare_to_gold

    gold = {eid: EventGold.model_validate(final_gold(eid)) for eid in ("E901", "E902")}
    human = {
        "E901": EventGold.model_validate(
            annotation("E901", "h", drop_offsets=False, new_multiplier=10)
        )
    }
    report = compare_to_gold(human, gold, "h")
    assert report.skipped_events == ["E902"]
    assert len(report.rows) == len(FieldName)
    [d] = report.disagreements
    assert (d["field"], d["value_a"], d["value_b"]) == ("new_multiplier", 10, 100)
    assert d["annotator_a"] == "h" and d["annotator_b"] == "gold"


def test_cli_human_check_leaves_gold_and_annotations_alone(ws):
    r = CliRunner()
    write_final_gold(ws)
    paths = ["--events-csv", str(ws / "events.csv"), "--gold-dir", str(ws / "gold")]
    text = ["--text-dir", str(ws / "text")]
    human = ["--ann-dir", str(ws / "gold" / "human")]
    out = r.invoke(app, ["gold-template", "all", "--annotator", "h", *paths, *human])
    assert out.exit_code == 0, out.output
    assert sorted(p.name for p in (ws / "gold/human").iterdir()) == ["E901.h.json", "E902.h.json"]
    assert not any((ws / "gold/annotations").iterdir())
    table = ws / "check.csv"
    check = ["gold-check", "--annotator", "h", *paths, *text, *human, "--table", str(table)]
    out = r.invoke(app, check)  # nothing filled in yet
    assert out.exit_code == 1 and "no finished" in out.output
    save_human(ws, annotation("E901", "h", new_multiplier=10))
    out = r.invoke(
        app,
        [
            "validate-gold",
            "--annotations",
            "--annotator",
            "h",
            "--fill-offsets",
            *paths,
            *text,
            *human,
        ],
    )
    assert out.exit_code == 1 and "E902" in out.output  # E902 still blank
    before = {p: p.read_bytes() for p in (ws / "gold").glob("E*.json")}
    out = r.invoke(app, check)
    assert out.exit_code == 0, out.output
    assert "1 disagreement(s)" in out.output and "E901 new_multiplier: h=10 gold=100" in out.output
    assert "E902" in out.output  # reported as not checked
    rows = list(csv.DictReader(table.open(encoding="utf-8")))
    assert len(rows) == len(FieldName) and "evidence_a" in rows[0]
    assert {p: p.read_bytes() for p in (ws / "gold").glob("E*.json")} == before
    assert not (ws / "gold" / "reconcile").exists()
