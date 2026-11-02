"""`ov` command-line interface.

Every command is a stub until its roadmap phase is built. Run `uv run ov --help` to see
the whole pipeline in order. When you build a phase, replace the `_todo(...)` call with a
call into the matching module (keep the logic in the module, not here).
"""

from pathlib import Path
from typing import Annotated

import typer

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
def check_events() -> None:
    """[Phase 2] Validate data/events.csv and write the frozen dev/test split (data/splits.json)."""
    _todo("Phase 2")


@app.command()
def ingest() -> None:
    """[Phase 3] Memo PDFs -> data/text/{memo_id}.txt + offsets (also distractors)."""
    _todo("Phase 3: ingest/pdf_to_text.py")


@app.command("gold-template")
def gold_template(event_id: EventArg) -> None:
    """[Phase 4] Write a blank annotation JSON (all fields, value: null) for an annotator."""
    _todo("Phase 4: gold/")


@app.command("validate-gold")
def validate_gold() -> None:
    """[Phase 4] Check gold JSON: schema, evidence is an exact memo substring, offsets match."""
    _todo("Phase 4: gold/validate.py")


@app.command("gold-agreement")
def gold_agreement() -> None:
    """[Phase 4] Per-field agreement between two annotators; list disagreements."""
    _todo("Phase 4: gold/agreement.py")


@app.command("gold-merge")
def gold_merge(event_id: EventArg) -> None:
    """[Phase 4] Write the final reconciled data/gold/{event_id}.json."""
    _todo("Phase 4: gold/")


@app.command("make-questions")
def make_questions() -> None:
    """[Phase 6] Write questions.jsonl and answers.jsonl (separate files)."""
    _todo("Phase 6: questions/generate.py")


@app.command("build-contexts")
def build_contexts(exp: ExpOpt) -> None:
    """[Phase 7] Build none / correct / correct+4 contexts per question."""
    _todo("Phase 7: contexts/build.py")


@app.command()
def run(
    config: Annotated[Path, typer.Option(help="Experiment config, e.g. configs/e1.yaml.")],
    split: Annotated[str, typer.Option(help="dev or test (test only after freeze).")] = "dev",
) -> None:
    """[Phase 8] Run inference on vLLM -> runs/{exp}/{run_id}/raw.jsonl."""
    _todo("Phase 8: inference/run.py")


@app.command()
def score(run_dir: RunOpt) -> None:
    """[Phase 9] Parse and score a run -> scored.parquet."""
    _todo("Phase 9: parsing/ + scoring/")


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
