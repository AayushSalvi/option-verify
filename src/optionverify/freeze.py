"""Guard for the test split (CLAUDE.md rule 3: tune on dev, freeze, then score test).

`ov run` and `ov run-agent` call `check_freeze` before generating anything on the test split.
It passes only if the git tag `freeze-v1` exists and nothing that determines results has
changed since it:

- prompts, experiment configs, parsing/scoring/verification/calc/question code and the frozen
  question, context and split files must match the tag (committed or not);
- `configs/models.yaml` may change its endpoints (`base_url`: the server moves) but not the
  model names or the decoding settings.

An explicit escape hatch exists for rehearsals: `--allow-unfrozen` or OV_ALLOW_UNFROZEN=1.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

FREEZE_TAG = "freeze-v1"
FROZEN_PATHS = [
    "prompts",
    "configs/e1.yaml",
    "configs/e2.yaml",
    "configs/e3.yaml",
    "configs/e4.yaml",
    "src/optionverify/parsing",
    "src/optionverify/scoring",
    "src/optionverify/verify",
    "src/optionverify/calc",
    "src/optionverify/questions",
    "src/optionverify/textmatch.py",
    "src/optionverify/memo_fields.py",
    "data/questions",
    "data/contexts",
    "data/splits.json",
]


class FreezeError(RuntimeError):
    pass


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
        )
    except FileNotFoundError as exc:
        raise FreezeError("git is not available, so the freeze cannot be verified") from exc


def _models_signature(raw: str) -> dict:
    cfg = yaml.safe_load(raw) or {}
    models = {k: v.get("name") for k, v in cfg.items() if k != "decoding" and isinstance(v, dict)}
    return {"models": models, "decoding": cfg.get("decoding")}


def check_freeze(
    split: str,
    *,
    allow_unfrozen: bool = False,
    repo: Path = Path("."),
    tag: str = FREEZE_TAG,
) -> str | None:
    """Raise FreezeError if `split` may not be run yet. Returns a warning when the check was
    bypassed deliberately, else None."""
    if split != "test":
        return None
    if allow_unfrozen or os.environ.get("OV_ALLOW_UNFROZEN") == "1":
        return f"WARNING: running the test split without verifying the {tag} freeze"

    if _git(repo, "rev-parse", "--is-inside-work-tree").returncode != 0:
        raise FreezeError(f"{repo} is not a git checkout, so the {tag} freeze cannot be verified")
    if _git(repo, "rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode != 0:
        raise FreezeError(
            f"the test split needs the git tag {tag!r} (prompts, parsers, scorers and verifier "
            f"rules frozen on dev). Create it with `git tag -a {tag} -m freeze` once dev "
            "tuning is done."
        )

    changed: set[str] = set()
    diff = _git(repo, "diff", "--name-only", tag, "--", *FROZEN_PATHS)
    changed.update(diff.stdout.split())
    status = _git(repo, "status", "--porcelain", "--", *FROZEN_PATHS)
    changed.update(line[3:] for line in status.stdout.splitlines())
    if changed:
        listing = "\n  ".join(sorted(changed))
        raise FreezeError(f"files changed since {tag}:\n  {listing}")

    tagged = _git(repo, "show", f"{tag}:configs/models.yaml")
    current = repo / "configs" / "models.yaml"
    if tagged.returncode == 0 and current.exists():
        if _models_signature(tagged.stdout) != _models_signature(current.read_text()):
            raise FreezeError(
                f"configs/models.yaml: model names or decoding changed since {tag} "
                "(only base_url may change)"
            )
    return None
