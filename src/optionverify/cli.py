"""`ov` command-line interface.

Every command is a stub until its roadmap phase is built. Run `uv run ov --help` to see
the whole pipeline in order. When you build a phase, replace the `_todo(...)` call with a
call into the matching module (keep the logic in the module, not here).
"""

import json
from pathlib import Path
from typing import Annotated

import typer

from optionverify import config as config_mod
from optionverify import events, freeze, schemas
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

ExpOpt = Annotated[str, typer.Option("--exp", help="Experiment id: e1, e2, e3, e4, or faitheval.")]
RunOpt = Annotated[Path, typer.Option("--run", help="Run folder, e.g. runs/e1/<run_id>.")]
EventArg = Annotated[str, typer.Argument(help="Event id, e.g. E007.")]


AllowUnfrozen = Annotated[
    bool,
    typer.Option(
        "--allow-unfrozen", help="Run the test split without the freeze-v1 check (rehearsals only)."
    ),
]


def _guard_freeze(split: str, allow_unfrozen: bool) -> None:
    try:
        warning = freeze.check_freeze(split, allow_unfrozen=allow_unfrozen)
    except freeze.FreezeError as exc:
        typer.secho(f"refusing to run split={split}: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    if warning:
        typer.secho(warning, fg=typer.colors.YELLOW, err=True)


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
AnnDirOpt = Annotated[
    Path | None,
    typer.Option(help="Annotation folder (default: <gold-dir>/annotations)."),
]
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
    ann_dir: AnnDirOpt = None,
) -> None:
    """[Phase 4] Write a blank annotation JSON (all fields, value: null) for an annotator."""
    ann_dir = ann_dir or gold_dir / "annotations"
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
    ann_dir: AnnDirOpt = None,
) -> None:
    """[Phase 4] Check gold JSON: schema, evidence is an exact memo substring, offsets match."""
    report = gold_validate.validate_gold(
        gold_dir,
        events_csv,
        text_dir,
        annotations=annotations,
        annotator=annotator,
        fill=fill_offsets,
        ann_dir=ann_dir,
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


@app.command("gold-check")
def gold_check(
    annotator: Annotated[str, typer.Option(help="Whose blind labels to check, e.g. aditya.")],
    ann_dir: Annotated[Path, typer.Option(help="Folder with the blind labels.")] = Path(
        "data/gold/human"
    ),
    events_csv: EventsOpt = Path("data/events.csv"),
    gold_dir: GoldDirOpt = Path("data/gold"),
    text_dir: TextDirOpt = Path("data/text"),
    table: Annotated[Path, typer.Option(help="Comparison CSV out.")] = Path(
        "results/tables/gold_human_check.csv"
    ),
) -> None:
    """[Phase 4] Human check: compare one annotator's blind labels with the final gold."""
    ready, not_ready = gold_agreement_mod.load_check_annotations(
        ann_dir, annotator, events_csv, text_dir
    )
    report = gold_agreement_mod.compare_to_gold(
        ready, gold_agreement_mod.load_final_gold(gold_dir), annotator
    )
    if not report.rows:
        typer.secho(
            f"no finished, valid file for {annotator!r} in {ann_dir} yet "
            f"(run `ov validate-gold --annotations --annotator {annotator} --ann-dir {ann_dir}`)",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)
    gold_agreement_mod.write_csv(report, table, gold_agreement_mod.CHECK_COLUMNS)
    for fname in schemas.FieldName:
        typer.echo(f"  {fname.value:<28} {report.rate(fname.value):6.1%}")
    n_events = len({r["event_id"] for r in report.rows})
    typer.secho(
        f"{annotator} vs gold: {report.rate():.1%} agreement over {len(report.rows)} fields in "
        f"{n_events} events; {len(report.disagreements)} disagreement(s); table -> {table}",
        fg=typer.colors.GREEN,
    )
    for r in report.disagreements:
        typer.echo(
            f"  {r['event_id']} {r['field']}: {annotator}={json.dumps(r['value_a'])} "
            f"gold={json.dumps(r['value_b'])}"
        )
    if not_ready:
        typer.secho(
            f"not checked (unfinished or invalid; see `ov validate-gold --annotations`): "
            f"{sorted(not_ready)}",
            fg=typer.colors.YELLOW,
        )
    if report.skipped_events:
        typer.echo(f"events with no file from {annotator}: {report.skipped_events}")


@app.command("make-questions")
def make_questions(
    gold_dir: Annotated[Path, typer.Option(help="Reconciled gold records.")] = Path("data/gold"),
    out_dir: Annotated[Path, typer.Option(help="Output folder.")] = Path("data/questions"),
    seed: Annotated[int, typer.Option(help="Seed for paraphrases and derived inputs.")] = 0,
    events_csv: EventsOpt = Path("data/events.csv"),
) -> None:
    """[Phase 6] Write questions.jsonl and answers.jsonl (separate files)."""
    q_path, a_path = questions_generate.make_questions(gold_dir, out_dir, seed, events_csv)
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
    allow_unfrozen: AllowUnfrozen = False,
) -> None:
    """[Phase 8] Run inference on vLLM -> runs/{exp}/{run_id}/raw.jsonl."""
    _guard_freeze(split, allow_unfrozen)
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


@app.command("make-counterfactuals")
def make_counterfactuals(
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
    n_events: Annotated[int, typer.Option(help="Events to perturb (about half well-known).")] = 15,
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """[Phase 13] Edit memos into consistent counterfactuals -> data/counterfactual/."""
    from optionverify.counterfactual import perturb

    result = perturb.make_counterfactuals(data_dir, n_events=n_events, seed=seed)
    typer.secho(
        f"make-counterfactuals OK: {result['variants']} variants for {len(result['events'])} "
        f"events -> {result['path']}",
        fg=typer.colors.GREEN,
    )
    for problem in result["rejected"]:
        typer.secho(f"rejected: {problem}", fg=typer.colors.YELLOW)


@app.command("run-agent")
def run_agent_cmd(
    split: Annotated[str, typer.Option(help="dev or test (test only after freeze).")] = "dev",
    model: Annotated[str, typer.Option(help="Key in configs/models.yaml.")] = "qwen3-8b",
    models: Annotated[Path, typer.Option(help="Model endpoints and decoding.")] = Path(
        "configs/models.yaml"
    ),
    think: Annotated[bool, typer.Option(help="Enable thinking.")] = False,
    seeds: Annotated[str, typer.Option(help="Comma-separated seeds.")] = "0",
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
    concurrency: Annotated[int, typer.Option(help="Parallel questions.")] = 4,
    verifier: Annotated[
        str, typer.Option(help="Checker in the graph: v0 (none; apply V1/V2 later), v1, v2.")
    ] = "v1",
    allow_unfrozen: AllowUnfrozen = False,
) -> None:
    """[Agent] Run the tool-using agent over a split -> runs/agent/{run_id}/raw.jsonl."""
    _guard_freeze(split, allow_unfrozen)
    from optionverify.agent import eval as agent_eval  # needs: uv sync --extra agent
    from optionverify.agent.graph import load_system_prompt
    from optionverify.agent.llm import OpenAIChatLLM
    from optionverify.agent.run import make_toolbox

    cfg = config_mod.load_models_config(models)
    ep = cfg.models[model]
    split_map = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
    qs = [
        q for q in inference_run.read_questions(Path("data/questions/questions.jsonl"))
        if split_map[q.event_id] == split
    ]  # fmt: skip
    seed_list = [int(s) for s in seeds.split(",")]
    summary = agent_eval.run_agent_eval(
        qs,
        lambda seed: OpenAIChatLLM(ep.base_url, ep.name, cfg.decoding_for(think), think, seed),
        make_toolbox(),
        model_key=model, think=think, seeds=seed_list, split=split,
        system_prompt=load_system_prompt(), limit=limit, concurrency=concurrency,
        verifier=verifier,
    )  # fmt: skip
    typer.secho(
        f"run-agent {summary['run_id']}: {summary['total']} rows ({summary['new']} new, "
        f"{summary['errors']} errors) {summary['statuses']} -> {summary['path']}",
        fg=typer.colors.RED if summary["errors"] else typer.colors.GREEN,
    )


@app.command("agent-report")
def agent_report(
    agent: Annotated[Path, typer.Option(help="Scored agent run, runs/agent/<id>.")],
    baseline: Annotated[Path | None, typer.Option(help="Scored E1 run to compare to.")] = None,
    baseline_condition: Annotated[str, typer.Option()] = "correct+4",
    baseline_model: Annotated[str | None, typer.Option()] = None,
    baseline_think: Annotated[bool | None, typer.Option()] = None,
    out_dir: Annotated[Path, typer.Option()] = Path("results/tables"),
    failures_dir: Annotated[Path, typer.Option()] = Path("results/failures"),
    questions: Annotated[Path, typer.Option()] = Path("data/questions/questions.jsonl"),
) -> None:
    """[Agent] Tool-use metrics and risk-coverage comparison vs. single-pass E1. Uses
    verdicts.parquet from `ov agent-verify` when present (agent+v0/v1/v2)."""
    import pandas as pd

    from optionverify.analysis import agent_report as report

    base = None
    if baseline is not None:
        base = report.load_baseline(baseline, baseline_condition, baseline_model, baseline_think)
    scored = pd.read_parquet(agent / "scored.parquet")
    vpath = agent / "verdicts.parquet"
    verdicts = pd.read_parquet(vpath) if vpath.exists() else None
    tables = report.build_report(scored, base, verdicts=verdicts)
    paths = report.write_report(tables, out_dir)
    paths.append(report.failure_cases(scored, verdicts, agent / "raw.jsonl", questions,
                                      failures_dir / "agent.md"))  # fmt: skip
    for p in paths:
        typer.secho(f"wrote {p}", fg=typer.colors.GREEN)
    typer.echo(tables["operating_points"].round(3).to_string(index=False))
    if "paired_vs_single_pass" in tables:
        p = tables["paired_vs_single_pass"]
        typer.echo(p[p["metric"] == "selective_risk"][["system", "diff", "lo", "hi",
                   "matched_coverage", "verdict"]].round(3).to_string(index=False))  # fmt: skip


@app.command("agent-verify")
def agent_verify(
    run_dir: RunOpt,
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
) -> None:
    """[Agent] V0/V1/V2 verdicts on a `--verifier v0` agent run -> verdicts.parquet."""
    from optionverify.agent.verify import verify_agent_run

    typer.secho(f"agent-verify OK -> {verify_agent_run(run_dir, data_dir)}", fg=typer.colors.GREEN)


@app.command()
def score(
    run_dir: RunOpt,
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
) -> None:
    """[Phase 9] Parse and score a run -> scored.parquet."""
    if run_dir.parent.name == "faitheval":
        from optionverify.faitheval import score as faitheval_score

        out = faitheval_score.score_run(run_dir, data_dir)
    else:
        out = score_mod.score_run(run_dir, data_dir)
    typer.secho(f"score OK -> {out}", fg=typer.colors.GREEN)


@app.command()
def verify(
    run_dir: RunOpt,
    config: Annotated[Path, typer.Option(help="E3 config.")] = Path("configs/e3.yaml"),
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
) -> None:
    """[Phase 14] Apply E3 verifiers (V0/V1/V2) to cached E1 outputs -> verdicts.parquet."""
    from optionverify.verify import run as verify_run

    cfg = config_mod.load_experiment_config(config)
    out = verify_run.verify_run(
        run_dir,
        verifiers=list(cfg.verifiers),
        conditions=[e.value for e in cfg.evidence],
        quote_match_threshold=cfg.quote_match_threshold,
        data_dir=data_dir,
    )
    typer.secho(f"verify OK -> {out}", fg=typer.colors.GREEN)


@app.command("e3-report")
def e3_report(
    run_dir: RunOpt,
    out_dir: Annotated[Path, typer.Option()] = Path("results/tables"),
    figures_dir: Annotated[Path, typer.Option()] = Path("results/figures"),
    config: Annotated[Path, typer.Option(help="E3 config.")] = Path("configs/e3.yaml"),
    curve: Annotated[
        bool, typer.Option(help="Also sweep V1 thresholds and draw the figure.")
    ] = True,
    failures_dir: Annotated[Path, typer.Option()] = Path("results/failures"),
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
) -> None:
    """[Phase 14] E3 tables with event-clustered CIs (run `ov verify` and `ov score` first)."""
    from optionverify.analysis import breakdowns
    from optionverify.analysis import e3_report as report

    verified = report.load_verified(run_dir)
    tables = report.build_tables(verified)
    tables["by_event_type"] = breakdowns.e3_by_event_type(verified, data_dir)
    if curve:
        cfg = config_mod.load_experiment_config(config)
        tables["curve"] = report.build_curve(
            run_dir, verified, operating_threshold=float(cfg.quote_match_threshold)
        )
    for p in report.write_tables(tables, out_dir):
        typer.secho(f"wrote {p}", fg=typer.colors.GREEN)
    if curve:
        for p in report.risk_coverage_figure(tables["curve"], figures_dir):
            typer.secho(f"wrote {p}", fg=typer.colors.GREEN)
    cases = report.failure_cases(
        verified, data_dir / "questions" / "questions.jsonl", failures_dir / "e3.md"
    )
    typer.secho(f"wrote {cases}", fg=typer.colors.GREEN)
    typer.echo(tables["operating"].round(3).to_string(index=False))


@app.command("ask")
def ask_cmd(
    question: Annotated[str, typer.Argument(help="A question about an option adjustment.")],
    model: Annotated[str, typer.Option(help="Key in configs/models.yaml.")] = "qwen3-8b",
    think: Annotated[bool, typer.Option(help="Enable thinking.")] = False,
    models: Annotated[Path, typer.Option(help="Model endpoints and decoding.")] = Path(
        "configs/models.yaml"
    ),
) -> None:
    """[Demo] BM25 top-5 -> answer -> V2 check -> answer with citation (needs a vLLM server)."""
    from optionverify.ask import ask

    r = ask(question, model_key=model, think=think, models_path=models)
    typer.echo(f"retrieved: {', '.join(r.retrieved)}")
    if r.status != "ok":
        typer.secho(f"model output unusable ({r.status})", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.echo(f"model:     {r.model_answer}  (cites {r.source_id})")
    if r.quote:
        typer.echo(f"quote:     {r.quote}")
    kept = r.v2 is not None and r.v2.keep
    typer.secho(f"V2:        {'kept' if kept else 'withheld'} ({r.v2.reason if r.v2 else ''})",
                fg=typer.colors.GREEN if kept else typer.colors.YELLOW)  # fmt: skip
    typer.secho(f"answer:    {r.final}", bold=True)


@app.command("mcp-serve")
def mcp_serve(
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
) -> None:
    """[Demo] Serve memo search, the calculator and the checkers over MCP (stdio).
    Needs `uv sync --extra mcp`; an MCP client starts this, it prints nothing itself."""
    from optionverify.mcpserver.server import build_server

    build_server(data_dir.resolve()).run("stdio")


@app.command("faitheval-fetch")
def faitheval_fetch(
    out_dir: Annotated[Path, typer.Option()] = Path("data/faitheval"),
    n_per_set: Annotated[int, typer.Option(help="Items per set (2 sets).")] = 150,
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """[Optional] Sample FaithEval counterfactual + unanswerable items -> data/faitheval/."""
    from optionverify.faitheval import data as fe_data

    result = fe_data.make_subset(out_dir, n_per_set=n_per_set, seed=seed)
    typer.secho(f"faitheval-fetch OK: {result['items']} items -> {result['path']}",
                fg=typer.colors.GREEN)  # fmt: skip


@app.command("v3-score")
def v3_score(
    run_dir: RunOpt,
    model: Annotated[str, typer.Option(help="MiniCheck checkpoint.")] = (
        "lytang/MiniCheck-RoBERTa-Large"
    ),
    device: Annotated[str | None, typer.Option(help="cuda / cpu (default: cuda if any).")] = None,
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
) -> None:
    """[E3, optional] MiniCheck support scores for cached E1 answers -> v3_scores.parquet.
    Needs `uv sync --extra v3`. Reads no labels."""
    from optionverify.v3 import minicheck

    scorer = minicheck.HFMiniCheck(model, device=device)
    ok, bad = minicheck.self_check(scorer)
    typer.echo(f"self-check: supported {ok:.3f} > contradicted {bad:.3f}")
    out = minicheck.score_run(run_dir, scorer, data_dir=data_dir)
    typer.secho(f"v3-score OK -> {out}", fg=typer.colors.GREEN)


@app.command("v3-calibrate")
def v3_calibrate(
    run_dir: RunOpt,
    out: Annotated[Path, typer.Option()] = Path("results/v3_threshold.json"),
) -> None:
    """[E3, optional] Pick the V3 threshold on a scored dev run (after v3-score, ov score)."""
    from optionverify.analysis import v3_report

    result = v3_report.calibrate(run_dir)
    v3_report.write_threshold(result, out)
    typer.secho(f"V3 threshold {result['threshold']} (dev, n_hallucinated="
                f"{result['n_hallucinated']}, n_correct={result['n_correct']}) -> {out}",
                fg=typer.colors.GREEN)  # fmt: skip


@app.command("v3-report")
def v3_report_cmd(
    run_dir: RunOpt,
    threshold_file: Annotated[Path, typer.Option()] = Path("results/v3_threshold.json"),
    tables_dir: Annotated[Path, typer.Option()] = Path("results/tables"),
    figures_dir: Annotated[Path, typer.Option()] = Path("results/figures"),
) -> None:
    """[E3, optional] V3 next to V0/V1/V2 on a test run (after ov verify, ov score, v3-score)."""
    from optionverify.analysis import v3_report

    tables = v3_report.build(run_dir, v3_report.read_threshold(threshold_file))
    paths = v3_report.write_tables(tables, tables_dir)
    paths += v3_report.figure(tables["curve"], figures_dir)
    for p in paths:
        typer.secho(f"wrote {p}", fg=typer.colors.GREEN)
    typer.echo(tables["operating"].round(3).to_string(index=False))


@app.command("bm25-report")
def bm25_report(
    run_dir: RunOpt,
    oracle: Annotated[
        Path | None,
        typer.Option(help="Scored E1 run with the `correct` condition, for bm25 - correct."),
    ] = None,
    data_dir: Annotated[Path, typer.Option(help="Data folder.")] = Path("data"),
    out_dir: Annotated[Path, typer.Option()] = Path("results/tables"),
) -> None:
    """[Phase 12] E1 BM25 add-on: recall@5, retrieval misses vs. generation errors (CIs)."""
    import pandas as pd

    from optionverify.analysis import bm25_report as report

    oracle_df = pd.read_parquet(oracle / "scored.parquet") if oracle else None
    tables = report.build_tables(report.load_bm25(run_dir, data_dir), oracle_df)
    for p in report.write_tables(tables, out_dir):
        typer.secho(f"wrote {p}", fg=typer.colors.GREEN)
    s = tables["errors"]
    s = s.assign(value=s.apply(lambda r: f"{r.point:.2f} [{r.lo:.2f}, {r.hi:.2f}]", axis=1))
    typer.echo(s.pivot_table(index=["model", "think"], columns="metric", values="value",
                             aggfunc="first").T.to_string())  # fmt: skip
    if "vs_oracle" in tables:
        typer.echo("\nbm25 minus correct memo (paired):")
        typer.echo(tables["vs_oracle"].round(3).to_string(index=False))


@app.command("e2-report")
def e2_report(
    run_dir: RunOpt,
    tables_dir: Annotated[Path, typer.Option()] = Path("results/tables"),
    figures_dir: Annotated[Path, typer.Option()] = Path("results/figures"),
    failures_dir: Annotated[Path, typer.Option()] = Path("results/failures"),
) -> None:
    """[Phase 13] E2 labels (memo vs. memory), tables with CIs, figure, failure cases, and
    the V1/V2 cross-check on altered-memo answers."""
    from optionverify.analysis import e2_report as report

    tables, paths = report.report(
        run_dir, tables_dir=tables_dir, figures_dir=figures_dir, failures_dir=failures_dir
    )
    for p in paths:
        typer.secho(f"wrote {p}", fg=typer.colors.GREEN)
    s = tables["summary"]
    s = s[(s["events"] == "all") & s["metric"].isin(["follows_memo", "prior_retained", "abstain"])]
    s = s.assign(value=s.apply(lambda r: f"{r.point:.2f} [{r.lo:.2f}, {r.hi:.2f}]", axis=1))
    typer.echo(
        s.pivot_table(index=["model", "think", "condition"], columns="metric", values="value",
                      aggfunc="first").to_string()
    )  # fmt: skip
    typer.echo("\nprobe (closed-book priors):")
    typer.echo(tables["probe"].round(2).to_string(index=False))
    typer.echo("\nverifier cross-check on these answers:")
    typer.echo(tables["verifier_crosscheck"].round(2).to_string(index=False))


@app.command()
def analyze(
    exp: ExpOpt,
    run_dirs: Annotated[
        list[Path], typer.Option("--run", help="Scored run folder; repeat --run to combine runs.")
    ],
    tables_dir: Annotated[Path, typer.Option()] = Path("results/tables"),
    figures_dir: Annotated[Path, typer.Option()] = Path("results/figures"),
    failures_dir: Annotated[Path, typer.Option()] = Path("results/failures"),
    questions: Annotated[Path, typer.Option()] = Path("data/questions/questions.jsonl"),
    data_dir: Annotated[Path, typer.Option(help="Data folder (events.csv).")] = Path("data"),
) -> None:
    """[Phase 12/15] E1 or E4 tables, main figure, and failure cases with event-clustered CIs.
    (E2 and E3 have their own commands: e2-report, e3-report.)"""
    if exp == "faitheval":
        import pandas as pd

        from optionverify.faitheval import report as fe_report

        df = pd.concat([pd.read_parquet(d / "scored.parquet") for d in run_dirs])
        tables = fe_report.build_tables(df)
        for p in fe_report.write_tables(tables, tables_dir):
            typer.secho(f"wrote {p}", fg=typer.colors.GREEN)
        typer.echo(tables["summary"].round(3).to_string(index=False))
        return
    if exp == "e4":
        from optionverify.analysis import e4_report

        df = e4_report.load_scored(run_dirs)
        tables = e4_report.build_tables(df)
        paths = e4_report.write_tables(tables, tables_dir)
        paths += e4_report.main_figure(tables["summary"], figures_dir)
        paths.append(e4_report.failure_cases(df, run_dirs, questions, failures_dir / "e4.md"))
        for p in paths:
            typer.secho(f"wrote {p}", fg=typer.colors.GREEN)
        p = tables["paired"]
        p = p[p["metric"] == "selective_risk"].assign(
            risk_diff=lambda d: d.apply(lambda r: f"{r['diff']:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]",
                                        axis=1)
        )  # fmt: skip
        typer.echo(p[["model", "think", "a", "b", "risk_diff", "matched_coverage", "verdict"]]
                   .to_string(index=False))  # fmt: skip
        return
    if exp != "e1":
        _todo(f"analysis for {exp}")
    from optionverify.analysis import breakdowns
    from optionverify.analysis import e1_report as report

    df = report.load_scored(run_dirs)
    tables = report.build_tables(df)
    tables["by_event_type"] = breakdowns.e1_by_event_type(df, data_dir)
    paths = report.write_tables(tables, tables_dir)
    paths += report.main_figure(tables["summary"], figures_dir)
    paths.append(report.failure_cases(df, run_dirs, questions, failures_dir / "e1.md"))
    for p in paths:
        typer.secho(f"wrote {p}", fg=typer.colors.GREEN)
    s = tables["summary"]
    s = s[s["metric"].isin(["coverage", "hallucination_rate", "accuracy_answerable"])]
    s = s.assign(value=s.apply(lambda r: f"{r.point:.2f} [{r.lo:.2f}, {r.hi:.2f}]", axis=1))
    typer.echo(
        s.pivot_table(index=["model", "think", "condition"], columns="metric", values="value",
                      aggfunc="first").to_string()
    )  # fmt: skip


if __name__ == "__main__":
    app()
