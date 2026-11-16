"""Phase 7: correct+4 holds the correct memo exactly once, positions are balanced, the build is
deterministic, and BM25 retrieval works."""

import json
from collections import Counter
from pathlib import Path

import pytest

from conftest import REPO_ROOT, read_jsonl
from optionverify.contexts.bm25 import MemoIndex, recall_at_k, retrieval_hits
from optionverify.contexts.build import (
    N_POSITIONS,
    Corpus,
    assign_positions,
    build_contexts,
    load_corpus,
    make_contexts,
    pick_distractors,
    read_questions,
)
from optionverify.schemas import DistractorKind, DistractorMeta, EvidenceLevel, QType, Question

DATA = REPO_ROOT / "data"
ALL = [EvidenceLevel.NONE, EvidenceLevel.CORRECT, EvidenceLevel.CORRECT_PLUS_4]


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return load_corpus(DATA)


@pytest.fixture(scope="module")
def questions() -> list[Question]:
    return read_questions(DATA / "questions" / "questions.jsonl")


@pytest.fixture(scope="module")
def built(corpus, questions):
    return build_contexts(questions, corpus, ALL, seed=0)


# --- build -----------------------------------------------------------------------------------


def test_one_context_per_question_and_condition(built, questions):
    assert len(built) == 3 * len(questions)
    assert {(b.question_id, b.condition) for b in built} == {
        (q.question_id, c) for q in questions for c in ALL
    }


def test_none_has_no_documents_and_correct_has_one(built, corpus, questions):
    event = {q.question_id: q.event_id for q in questions}
    for b in built:
        if b.condition == EvidenceLevel.NONE:
            assert b.items == [] and b.correct_source_id is None
        if b.condition == EvidenceLevel.CORRECT:
            assert [i.source_id for i in b.items] == [corpus.correct_memo[event[b.question_id]]]


def test_correct_plus_4_contains_the_correct_memo_exactly_once(built, corpus, questions):
    event = {q.question_id: q.event_id for q in questions}
    for b in built:
        if b.condition != EvidenceLevel.CORRECT_PLUS_4:
            continue
        ids = [i.source_id for i in b.items]
        correct = corpus.correct_memo[event[b.question_id]]
        assert len(ids) == 5 and len(set(ids)) == 5
        assert ids.count(correct) == 1
        assert ids[b.correct_position - 1] == correct
        # Distractors are never any event's authentic memo.
        others = set(corpus.correct_memo.values()) - {correct}
        assert not set(ids) & others


def test_correct_position_is_balanced_over_1_to_5(built):
    counts = Counter(
        b.correct_position for b in built if b.condition == EvidenceLevel.CORRECT_PLUS_4
    )
    assert set(counts) == set(range(1, N_POSITIONS + 1))
    assert max(counts.values()) - min(counts.values()) <= 1


def test_positions_are_balanced_within_each_event_too(built):
    by_event: dict[str, list[int]] = {}
    for b in built:
        if b.condition == EvidenceLevel.CORRECT_PLUS_4:
            by_event.setdefault(b.question_id.split("-")[0], []).append(b.correct_position)
    # No event puts its correct memo in the same slot for every question.
    assert all(len(set(p)) > 1 for p in by_event.values())


def test_same_seed_gives_identical_output_and_other_seed_differs(corpus, questions):
    a = build_contexts(questions, corpus, ALL, seed=0)
    b = build_contexts(questions, corpus, ALL, seed=0)
    c = build_contexts(questions, corpus, ALL, seed=1)
    assert a == b
    assert a != c


def test_distractors_cover_distinct_kinds_where_possible(built, corpus):
    for b in built:
        if b.condition != EvidenceLevel.CORRECT_PLUS_4:
            continue
        event_id = b.question_id.split("-")[0]
        linked = {d.distractor_kind for d in corpus.distractors if d.for_event_id == event_id}
        assert len(set(b.distractor_kinds.values())) >= min(len(linked), 4)


def test_pick_distractors_falls_back_to_the_shared_pool():
    def meta(i: int, event: str, kind: DistractorKind) -> DistractorMeta:
        return DistractorMeta(
            memo_id=f"D{i}", ticker="T", event_type="X", memo_date="2020-01-01",
            distractor_kind=kind, for_event_id=event,
        )  # fmt: skip

    ds = [meta(1, "E001", DistractorKind.SAME_WEEK), meta(2, "E001", DistractorKind.SUPERSEDED)]
    ds += [meta(i, "E002", DistractorKind.LOOKALIKE) for i in range(3, 8)]
    corpus = Corpus(texts={}, correct_memo={}, distractors=ds)
    import random

    picked = pick_distractors(corpus, "E001", random.Random(0))
    assert len(picked) == 4 and len({d.memo_id for d in picked}) == 4
    assert {"D1", "D2"} <= {d.memo_id for d in picked}  # linked ones come first


def test_assign_positions_blocks_of_five():
    ids = [f"E00{e}-Q{i}" for e in (1, 2) for i in range(1, 6)]
    pos = assign_positions(ids, seed=3)
    assert sorted(pos[i] for i in ids[:5]) == [1, 2, 3, 4, 5]
    assert sorted(pos[i] for i in ids[5:]) == [1, 2, 3, 4, 5]


def test_make_contexts_writes_model_rows_without_the_answer_marker(tmp_path: Path):
    ctx, meta = make_contexts(DATA, DATA / "questions" / "questions.jsonl", tmp_path, "e1", 0)
    rows, metas = read_jsonl(ctx), read_jsonl(meta)
    assert len(rows) == len(metas)
    assert set(rows[0]) == {"question_id", "condition", "items"}  # the model never sees position
    assert all(set(i) == {"source_id", "text"} for r in rows for i in r["items"])
    assert {"correct_position", "correct_source_id"} <= set(metas[0])
    assert json.loads(json.dumps(rows[0]))  # serializable


# --- BM25 ------------------------------------------------------------------------------------


def test_bm25_ranks_the_matching_memo_first_and_is_deterministic():
    texts = {
        "A": "XYZ stock split 2-for-1 strike divided by 2",
        "B": "ABCD special dividend strike reduced by 1.50",
        "C": "unrelated merger memo",
    }
    ix = MemoIndex(texts)
    assert ix.retrieve("XYZ split strike", k=3)[0] == "A"
    assert ix.retrieve("ABCD dividend", k=1) == ["B"]
    assert ix.retrieve("anything", k=3) == ix.retrieve("anything", k=3)


def test_recall_at_k_on_a_toy_corpus():
    ix = MemoIndex({"A": "alpha split", "B": "beta dividend", "C": "gamma merger"})
    qs = [
        Question(question_id="E001-Q1", event_id="E001", qtype=QType.LOOKUP,
                 field="effective_date", text="alpha split date"),
        Question(question_id="E002-Q1", event_id="E002", qtype=QType.LOOKUP,
                 field="effective_date", text="beta dividend date"),
    ]  # fmt: skip
    assert recall_at_k(ix, qs, {"E001": "A", "E002": "B"}, k=1) == 1.0
    assert recall_at_k(ix, qs, {"E001": "C", "E002": "B"}, k=1) == 0.5
    assert retrieval_hits(ix, qs, {"E001": "C", "E002": "B"}, k=1)["E001-Q1"] is False


def test_bm25_recall_at_5_on_real_corpus(corpus, questions):
    ix = MemoIndex(corpus.texts)
    assert recall_at_k(ix, questions, corpus.correct_memo, k=5) >= 0.7
