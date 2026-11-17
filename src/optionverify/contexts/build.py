"""Build the ordered list of (source_id, text) documents per question and condition.

Phase 7. Command: `ov build-contexts --exp e1`.

Conditions (EvidenceLevel): `none` (no documents), `correct` (the event's memo), and
`correct+4` (the memo plus 4 distractors, one of each kind where possible). The correct
memo's position in `correct+4` is balanced over 1-5. Everything is seeded, so rebuilding
gives identical output.

This module never reads labels or answer keys: the correct memo comes from events.csv.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from optionverify.schemas import (
    ContextItem,
    DistractorKind,
    DistractorMeta,
    EvidenceLevel,
    Question,
)

N_DISTRACTORS = 4
N_POSITIONS = N_DISTRACTORS + 1


@dataclass(frozen=True)
class Corpus:
    """All memo texts plus the links the builder needs. Holds no labels."""

    texts: dict[str, str]  # memo_id -> text, authentic and distractor
    correct_memo: dict[str, str]  # event_id -> authentic memo_id
    distractors: list[DistractorMeta]


@dataclass(frozen=True)
class BuiltContext:
    question_id: str
    condition: EvidenceLevel
    items: list[ContextItem]
    correct_source_id: str | None  # None for `none`
    correct_position: int | None  # 1-based; None for `none`
    distractor_kinds: dict[str, str]  # source_id -> kind (for analysis, not for the model)


# --------------------------------------------------------------------------- loading


def read_questions(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        return [Question.model_validate_json(line) for line in f if line.strip()]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_corpus(data_dir: Path) -> Corpus:
    texts: dict[str, str] = {}
    correct_memo: dict[str, str] = {}
    with (data_dir / "events.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            correct_memo[row["event_id"]] = row["memo_id"]
            texts[row["memo_id"]] = _read_text(data_dir / "text" / f"{row['memo_id']}.txt")
    distractors: list[DistractorMeta] = []
    with (data_dir / "distractors" / "index.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            meta = DistractorMeta.model_validate(row)
            if meta.memo_id in correct_memo.values():
                raise ValueError(f"distractor {meta.memo_id} is also an authentic event memo")
            distractors.append(meta)
            texts[meta.memo_id] = _read_text(
                data_dir / "distractors" / "text" / f"{meta.memo_id}.txt"
            )
    return Corpus(texts=texts, correct_memo=correct_memo, distractors=distractors)


# --------------------------------------------------------------------------- selection


def pick_distractors(
    corpus: Corpus, event_id: str, rng: random.Random, n: int = N_DISTRACTORS
) -> list[DistractorMeta]:
    """n distractors for an event: one of each kind where possible from those linked to the
    event, then more linked ones, then the shared pool (other events' distractors)."""
    by_kind: dict[DistractorKind, list[DistractorMeta]] = defaultdict(list)
    for d in corpus.distractors:
        if d.for_event_id == event_id:
            by_kind[d.distractor_kind].append(d)
    chosen: list[DistractorMeta] = []
    kinds = sorted(by_kind, key=lambda k: k.value)
    rng.shuffle(kinds)
    for kind in kinds:
        if len(chosen) < n:
            chosen.append(rng.choice(sorted(by_kind[kind], key=lambda d: d.memo_id)))
    taken = {d.memo_id for d in chosen}
    linked_rest = sorted(
        (d for ds in by_kind.values() for d in ds if d.memo_id not in taken),
        key=lambda d: d.memo_id,
    )
    rng.shuffle(linked_rest)
    chosen += linked_rest[: n - len(chosen)]
    if len(chosen) < n:
        taken = {d.memo_id for d in chosen}
        shared = sorted(
            (
                d
                for d in corpus.distractors
                if d.for_event_id != event_id and d.memo_id not in taken
            ),
            key=lambda d: d.memo_id,
        )
        rng.shuffle(shared)
        chosen += shared[: n - len(chosen)]
    if len(chosen) < n:
        raise ValueError(f"not enough distractors for {event_id}")
    return chosen


def assign_positions(question_ids: list[str], seed: int) -> dict[str, int]:
    """Correct-memo position (1-5) per question. Questions are taken in id order in blocks of
    5; each block uses a shuffled 1-5, so counts per position differ by at most 1."""
    rng = random.Random(f"{seed}:positions")
    positions: dict[str, int] = {}
    block: list[int] = []
    for qid in sorted(question_ids):
        if not block:
            block = list(range(1, N_POSITIONS + 1))
            rng.shuffle(block)
        positions[qid] = block.pop()
    return positions


def build_contexts(
    questions: list[Question],
    corpus: Corpus,
    conditions: list[EvidenceLevel],
    seed: int = 0,
) -> list[BuiltContext]:
    positions = assign_positions([q.question_id for q in questions], seed)
    built: list[BuiltContext] = []
    for q in sorted(questions, key=lambda q: q.question_id):
        memo_id = corpus.correct_memo[q.event_id]
        correct = ContextItem(source_id=memo_id, text=corpus.texts[memo_id])
        for condition in conditions:
            if condition == EvidenceLevel.NONE:
                built.append(BuiltContext(q.question_id, condition, [], None, None, {}))
            elif condition == EvidenceLevel.CORRECT:
                built.append(BuiltContext(q.question_id, condition, [correct], memo_id, 1, {}))
            else:
                rng = random.Random(f"{seed}:{q.question_id}:distractors")
                picked = pick_distractors(corpus, q.event_id, rng)
                items = [
                    ContextItem(source_id=d.memo_id, text=corpus.texts[d.memo_id]) for d in picked
                ]
                pos = positions[q.question_id]
                items.insert(pos - 1, correct)
                kinds = {d.memo_id: d.distractor_kind.value for d in picked}
                built.append(BuiltContext(q.question_id, condition, items, memo_id, pos, kinds))
    return built


# --------------------------------------------------------------------------- output


def write_contexts(built: list[BuiltContext], out_dir: Path, exp: str) -> tuple[Path, Path]:
    """contexts rows go to the model; meta rows (which doc is correct) are for analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx_path, meta_path = out_dir / f"{exp}.jsonl", out_dir / f"{exp}_meta.jsonl"
    with (
        ctx_path.open("w", encoding="utf-8", newline="\n") as cf,
        meta_path.open("w", encoding="utf-8", newline="\n") as mf,
    ):
        for b in built:
            row = {
                "question_id": b.question_id,
                "condition": b.condition.value,
                "items": [i.model_dump() for i in b.items],
            }
            meta = {
                "question_id": b.question_id,
                "condition": b.condition.value,
                "correct_source_id": b.correct_source_id,
                "correct_position": b.correct_position,
                "distractor_kinds": b.distractor_kinds,
            }
            cf.write(json.dumps(row, ensure_ascii=False) + "\n")
            mf.write(json.dumps(meta, ensure_ascii=False) + "\n")
    return ctx_path, meta_path


def make_contexts(
    data_dir: Path, questions_path: Path, out_dir: Path, exp: str = "e1", seed: int = 0
) -> tuple[Path, Path]:
    conditions = [EvidenceLevel.NONE, EvidenceLevel.CORRECT, EvidenceLevel.CORRECT_PLUS_4]
    built = build_contexts(read_questions(questions_path), load_corpus(data_dir), conditions, seed)
    return write_contexts(built, out_dir, exp)
