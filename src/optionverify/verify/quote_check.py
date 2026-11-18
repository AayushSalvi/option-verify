"""V1: quote-check verifier (docs/EXPERIMENTS.md E3).

Keep an answer only if its source_id was in context AND the quote fuzzy-matches inside that
document (rapidfuzz partial_ratio >= 90) AND the normalized answer appears in the quote.
A withheld answer becomes UNKNOWN; a verifier never substitutes a different value.

Sees only the answer, its citation, and the documents in context. Never labels.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from optionverify.schemas import UNKNOWN, ContextItem, DerivedField, FieldName, Value
from optionverify.textmatch import THRESHOLD, is_supported, quote_in_document


@dataclass(frozen=True)
class VerifierDecision:
    keep: bool
    reason: str
    score: float | None = None  # V2 reports 1.0 (matches memo) or 0.0


def quote_check(
    answer: Value,
    source_id: str | None,
    quote: str | None,
    context: list[ContextItem],
    *,
    field: FieldName | DerivedField | None = None,
    computed_values: Collection[Value] = (),
    threshold: float = THRESHOLD,
    question: str | None = None,
) -> VerifierDecision:
    """V1. For derived answers the quote must state the rule and, when `question` is given, the
    answer must follow from the cited memo (see textmatch.is_supported). `computed_values`
    (results a calculator tool returned) are trusted on the quote alone only when there is no
    question to recompute from."""
    if answer == UNKNOWN:
        return VerifierDecision(True, "abstention needs no verification")
    if not source_id or not quote:
        return VerifierDecision(False, "no citation")
    doc = next((d for d in context if d.source_id == source_id), None)
    if doc is None:
        return VerifierDecision(False, f"source {source_id} was not in context")
    if not quote_in_document(quote, doc.text, threshold):
        return VerifierDecision(False, "quote not found in cited document")
    if question is None and any(answer == v and type(answer) is type(v) for v in computed_values):
        return VerifierDecision(True, "computed value; quote verified")
    if not is_supported(field, answer, source_id, quote, context, threshold, question):
        return VerifierDecision(False, "answer value not in quote")
    return VerifierDecision(True, "supported")
