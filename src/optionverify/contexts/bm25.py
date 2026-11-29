"""BM25 retrieval for the E1 end-to-end add-on.

Phase 7. An index over all memos (authentic + distractors), top-k retrieval per question,
and a recall@k helper that tells retrieval misses apart from generation errors.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from optionverify.schemas import Question

_TOKEN_RE = re.compile(r"[a-z0-9]+")
TOP_K = 5  # EXPERIMENTS.md E1 add-on: top-5 per question


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class MemoIndex:
    """BM25 over memo texts. Ties break on memo_id so results are deterministic."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.ids = sorted(texts)
        self._bm25 = BM25Okapi([tokenize(texts[i]) for i in self.ids])

    def retrieve(self, query: str, k: int = 5) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.ids)), key=lambda i: (-scores[i], self.ids[i]))
        return [self.ids[i] for i in ranked[:k]]


def retrieval_hits(
    index: MemoIndex, questions: list[Question], correct_memo: dict[str, str], k: int = 5
) -> dict[str, bool]:
    """question_id -> whether the event's authentic memo is in the top k."""
    return {q.question_id: correct_memo[q.event_id] in index.retrieve(q.text, k) for q in questions}


def recall_at_k(
    index: MemoIndex, questions: list[Question], correct_memo: dict[str, str], k: int = 5
) -> float:
    hits = retrieval_hits(index, questions, correct_memo, k)
    return sum(hits.values()) / len(hits) if hits else 0.0
