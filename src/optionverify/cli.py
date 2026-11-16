"""`ov` command-line interface.

Every command is a stub until its roadmap phase is built. Run `uv run ov --help` to see
the whole pipeline in order. When you build a phase, replace the `_todo(...)` call with a
call into the matching module (keep the logic in the module, not here).
"""

import json
from pathlib import Path
from typing import Annotated

import typer

from optionverify import events, schemas
from optionverify.contexts import build as contexts_build
from optionverify.gold import agreement as gold_agreement_mod
from optionverify.gold import merge as gold_merge_mod
from optionverify.gold import validate as gold_validate
from optionverify.inference import run as inference_run
from optionverify.ingest import pdf_to_text
from optionverify.questions import generate as questions_generate
from optionverify.scoring import score as score_mod

app = typer.Typer(
    help="OptionVerify: LLM hallucination of OCC option contract terms, and verification.",
    no_args_is_help=True,
    add_completion=False,
)

ExpOpt = Annotated[str, typer.Option("--exp", help="Experiment id: e1, e2, e3, or e4.")]
RunOpt = Annotated[Path, typer.Option("--run", help="Run folder, e.g. runs/e1/<run_id>.")]
EventArg = Annotated[str, typer.Argument(help="Event id, e.g. E007.")]


def _todo(phase: str) -> None:
    typer.secho(f"Not implemented yet ({phase}).", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(code=1)


@app.command("check-events")
def check_events(
    events_csv: Annotated[Path, typer.Option(help="Event list.")] = Path("data/events.csv"),
    memos_dir: Annotated[Path, typer.Option(help="Memo PDFs.")] = Path("data/raw/memos"),
    splits: Annotated[Path, typer.Option(help="Frozen split file.")] = Path("data/splits.json"),
) -> None:
    """[Phase 2] Validate data/events.csv and write the frozen dev/test split (data/splits.json)."""
    report = events.check_events(events_csv, memos_dir)
    written = events.resolve_splits(report, splits) if report.ok else False
    for w in report.warnings:
        typer.secho(f"warning: {w}", fg=typer.colors.YELLOW)
    for e in report.errors:
        typer.secho(f"error: {e}", fg=typer.colors.RED)
    if not report.ok:
        typer.secho(
            f"check-events FAILED: {len(report.errors)} error(s); {len(report.events)} rows parsed",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)
    n_dev = sum(1 for v in json.loads(splits.read_text(encoding="utf-8")).values() if v == "dev")
    action = "wrote" if written else "verified frozen"
    typer.secho(
        f"check-events OK: {len(report.events)} events; {action} {splits} ({n_dev} dev)",
        fg=typer.colors.GREEN,
    )


@app.command()
def ingest(
    memos_dir: Annotated[Path, typer.Option(help="Event memo PDFs.")] = Path("data/raw/memos"),
    text_dir: Annotated[Path, typer.Option(help="Event memo text out.")] = Path("data/text"),
    distractors_dir: Annotated[Path, typer.Option(help="Distractor PDFs.")] = Path(
        "data/distractors/raw"
    ),
    distractors_text_dir: Annotated[Path, typer.Option(help="Distractor text out.")] = Path(
        "data/distractors/text"
    ),
) -> None:
    """[Phase 3] Memo PDFs -> data/text/{memo_id}.txt + offsets (also distractors)."""
    failed = False
    for label, src, dst in [
        ("event memos", memos_dir, text_dir),
        ("distractors", distractors_dir, distractors_text_dir),
    ]:
        report = pdf_to_text.ingest_dir(src, dst)
        for w in report.warnings:
            typer.secho(f"warning: {w}", fg=typer.colors.YELLOW)
        for stem, err in report.failures:
            typer.secho(f"error: {stem}: {err}", fg=typer.colors.RED)
        color = typer.colors.GREEN if report.ok else typer.colors.RED
        typer.secho(
            f"{label}: wrote {len(report.written)} -> {dst} ({len(report.failures)} failed)",
            fg=color,
        )
        failed = failed or not report.ok
    if failed:
        raise typer.Exit(code=1)


EventsOpt = Annotated[Path, typer.Option(help="Event list.")]
GoldDirOpt = Annotated[Path, typer.Option(help="Gold folder (annotations/ and reconcile/ inside).")]
TextDirOpt = Annotated[Path, typer.Option(help="Memo text from `ov ingest`.")]
EventOrAllArg = Annotated[str, typer.Argument(help="Event id (e.g. E007) or 'all'.")]


def _select_events(event_id: str, events_csv: Path) -> list:
    index, errors = gold_validate.load_event_index(events_csv)
    if errors:
        typer.secho(f"events.csv has errors; run `ov check-events` ({errors[0]})", fg="red")
        raise typer.Exit(code=1)
    if event_id == "all":
        return [index[k] for k in sorted(index)]
    if event_id not in index:
        typer.secho(f"{event_id} is not in {events_csv}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    return [index[event_id]]


@app.command("gold-template")
def gold_template(
    event_id: EventOrAllArg,
    annotator: Annotated[str, typer.Option(help="Annotator name, e.g. A or opus.")],
    events_csv: EventsOpt = Path("data/events.csv"),
    gold_dir: GoldDirOpt = Path("data/gold"),
    force: Annotated[bool, typer.Option(help="Overwrite existing annotation files.")] = False,
) -> None:
    """[Phase 4] Write a blank annotation JSON (all fields, value: null) for an annotator."""
    ann_dir = gold_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    written, kept = 0, 0
    for event in _select_events(event_id, events_csv):
        path = ann_dir / f"{event.event_id}.{annotator}.json"
        if path.exists() and not force:
            kept += 1
            continue
        template = gold_merge_mod.make_template(event, annotator)
        path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8", newline="\n")
        written += 1
    typer.secho(
        f"wrote {written} template(s) to {ann_dir}; kept {kept} existing (use --force)",
        fg=typer.colors.GREEN,
    )


@app.command("validate-gold")
def validate_gold(
    annotations: Annotated[bool, typer.Option(help="Check drafts, not final gold.")] = False,
    annotator: Annotated[str | None, typer.Option(help="Only this annotator's drafts.")] = None,
    fill_offsets: Annotated[bool, typer.Option(help="Fill missing offsets from quotes.")] = False,
    events_csv: EventsOpt = Path("data/events.csv"),
    gold_dir: GoldDirOpt = Path("data/gold"),
    text_dir: TextDirOpt = Path("data/text"),
) -> None:
    """[Phase 4] Check gold JSON: schema, evidence is an exact memo substring, offsets match."""
    report = gold_validate.validate_gold(
        gold_dir,
        events_csv,
        text_dir,
        annotations=annotations,
        annotator=annotator,
        fill=fill_offsets,
    )
    for w in report.warnings:
        typer.secho(f"warning: {w}", fg=typer.colors.YELLOW)
    for e in report.errors:
        typer.secho(f"error: {e}", fg=typer.colors.RED)
    what = "annotation file(s)" if annotations else "gold file(s)"
    if not report.ok:
        typer.secho(
            f"validate-gold FAILED: {len(report.errors)} error(s) in {len(report.checked)} {what}",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)
    typer.secho(
        f"validate-gold OK: {len(report.checked)} {what}, {len(report.warnings)} warning(s)",
        fg=typer.colors.GREEN,
    )


@app.command("gold-agreement")
def gold_agreement(
    gold_dir: GoldDirOpt = Path("data/gold"),
    table: Annotated[Path, typer.Option(help="Agreement CSV out.")] = Path(
        "results/tables/gold_agreement.csv"
    ),
) -> None:
    """[Phase 4] Per-field agreement between two annotators; list disagreements."""
    annotations, errors = gold_agreement_mod.load_annotations(gold_dir / "annotations")
    report = gold_agreement_mod.compare(annotations)
    for e in errors + report.errors:
        typer.secho(f"error: {e}", fg=typer.colors.RED)
    if not report.rows:
        typer.secho("no event has 2 valid annotations yet", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    gold_agreement_mod.write_csv(report, table)
    files = gold_agreement_mod.write_reconcile_files(report, annotations, gold_dir / "reconcile")
    for fname in schemas.FieldName:
        typer.echo(f"  {fname.value:<28} {report.rate(fname.value):6.1%}")
    n_events = len({r["event_id"] for r in report.rows})
    typer.secho(
        f"agreement {report.rate():.1%} over {len(report.rows)} fields in {n_events} events; "
        f"{len(report.disagreements)} disagreement(s) in {len(files)} reconcile file(s); "
        f"table -> {table}",
        fg=typer.colors.GREEN,
    )
    if report.skipped_events:
        typer.echo(f"events with < 2 annotations: {report.skipped_events}")
    if errors:
        raise typer.Exit(code=1)


@app.command("gold-merge")
def gold_merge(
    event_id: EventOrAllArg,
    events_csv: EventsOpt = Path("data/events.csv"),
    gold_dir: GoldDirOpt = Path("data/gold"),
    text_dir: TextDirOpt = Path("data/text"),
) -> None:
    """[Phase 4] Write the final reconciled data/gold/{event_id}.json."""
    annotations, errors = gold_agreement_mod.load_annotations(gold_dir / "annotations")
    for e in errors:
        typer.secho(f"error: {e}", fg=typer.colors.RED)
    failed = bool(errors)
    for event in _select_events(event_id, events_csv):
        res_path = gold_dir / "reconcile" / f"{event.event_id}.json"
        resolution = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
        text = gold_validate.read_memo_text(text_dir, event.memo_id)
        try:
            gold = gold_merge_mod.merge_event(annotations.get(event.event_id, {}), resolution, text)
        except (gold_merge_mod.MergeError, ValueError) as err:
            typer.secho(f"error: {event.event_id}: {err}", fg=typer.colors.RED)
            failed = True
            continue
        path = gold_merge_mod.write_gold(gold, gold_dir)
        typer.echo(f"wrote {path}")
    if failed:
        raise typer.Exit(code=1)


@app.command("make-questions")
def make_questions(
    gold_dir: Annotated[Path, typer.Option(help="Reconciled gold records.")] = Path("data/gold"),
    out_dir: Annotated[Path, typer.Option(help="Output folder.")] = Path("data/questions"),
    seed: Annotated[int, typer.Option(help="Seed for paraphrases and derived inputs.")] = 0,
) -> None:
    """[Phase 6] Write questions.jsonl and answers.jsonl (separate files)."""
    q_path, a_path = questions_generate.make_questions(gold_dir, out_dir, seed)
    n = sum(1 for _ in q_path.open(encoding="utf-8"))
    typer.secho(f"make-questions OK: {n} questions -> {q_path}, {a_path}", fg=typer.colors.GREEN)


@app.command("build-contexts")
def build_contexts(
    exp: ExpOpt,
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
    questions: Annotated[Path, typer.Option(help="Questions file.")] = Path(
        "data/questions/questions.jsonl"
    ),
    out_dir: Annotated[Path, typer.Option(help="Output folder.")] = Path("data/contexts"),
    seed: Annotated[int, typer.Option(help="Seed for distractors and positions.")] = 0,
) -> None:
    """[Phase 7] Build none / correct / correct+4 contexts per question."""
    if exp != "e1":
        _todo(f"Phase {'13' if exp == 'e2' else '14'}: contexts for {exp}")
    ctx, meta = contexts_build.make_contexts(data_dir, questions, out_dir, exp, seed)
    n = sum(1 for _ in ctx.open(encoding="utf-8"))
    typer.secho(f"build-contexts OK: {n} contexts -> {ctx}, {meta}", fg=typer.colors.GREEN)


@app.command()
def run(
    config: Annotated[Path, typer.Option(help="Experiment config, e.g. configs/e1.yaml.")],
    split: Annotated[str, typer.Option(help="dev or test (test only after freeze).")] = "dev",
    models: Annotated[Path, typer.Option(help="Model endpoints and decoding.")] = Path(
        "configs/models.yaml"
    ),
    limit: Annotated[
        int | None, typer.Option(help="Only the first N questions (smoke runs).")
    ] = None,
) -> None:
    """[Phase 8] Run inference on vLLM -> runs/{exp}/{run_id}/raw.jsonl."""
    summary = inference_run.run_experiment(config, split, models_path=models, limit=limit)
    color = typer.colors.RED if summary["errors"] else typer.colors.GREEN
    typer.secho(
        f"run {summary['run_id']}: {summary['total']} requests "
        f"({summary['cached']} cached, {summary['new']} new, {summary['errors']} errors) "
        f"-> {summary['path']}",
        fg=color,
    )
    if summary["errors"]:
        raise typer.Exit(code=1)


@app.command()
def score(
    run_dir: RunOpt,
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
) -> None:
    """[Phase 9] Parse and score a run -> scored.parquet."""
    out = score_mod.score_run(run_dir, data_dir)
    typer.secho(f"score OK -> {out}", fg=typer.colors.GREEN)


@app.command()
def verify(run_dir: RunOpt) -> None:
    """[Phase 14] Apply E3 verifiers (V0/V1/V2) to cached E1 outputs."""
    _todo("Phase 14: verify/")


@app.command()
def analyze(exp: ExpOpt) -> None:
    """[Phase 12+] Tables, figures, and failure cases with event-clustered CIs."""
    _todo("Phase 12: analysis/")


if __name__ == "__main__":
    app()
