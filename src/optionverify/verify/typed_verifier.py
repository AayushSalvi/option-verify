"""V2: typed verifier (docs/EXPERIMENTS.md E3).

Parse the cited memo into typed fields with regex rules (memo_fields.py), recompute derived
values with calc/, and compare to the asserted answer. If extraction fails or is ambiguous,
withhold: a verifier never substitutes a different value.

Sees only the question, the asserted answer, the cited source_id, and the documents in
context. Never labels.
"""

from __future__ import annotations

from optionverify.memo_fields import (  # noqa: F401 - re-exported for callers and tests
    Extraction,
    expected_derived,
    extract_fields,
    infer_field,
)
from optionverify.schemas import (
    UNKNOWN,
    ContextItem,
    DerivedField,
    FieldName,
    Value,
    canonical_field_value,
)
from optionverify.verify.quote_check import VerifierDecision

# --------------------------------------------------------------------------- the verifier


def _same(field_: FieldName | DerivedField, a: Value, b: Value) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) <= 0.001
    if isinstance(a, str) and isinstance(b, str) and isinstance(field_, FieldName):
        return canonical_field_value(field_, a) == canonical_field_value(field_, b)
    return False


def typed_check(
    answer: Value,
    source_id: str | None,
    context: list[ContextItem],
    *,
    question: str,
    field_: FieldName | DerivedField | None = None,
) -> VerifierDecision:
    """V2. `field_` may be passed (E3 knows each question's field); otherwise it is inferred
    from the question text."""
    if answer == UNKNOWN:
        return VerifierDecision(True, "abstention needs no verification", 1.0)
    if not source_id:
        return VerifierDecision(False, "no citation", 0.0)
    doc = next((d for d in context if d.source_id == source_id), None)
    if doc is None:
        return VerifierDecision(False, f"source {source_id} was not in context", 0.0)
    target = field_ or infer_field(question)
    if target is None:
        return VerifierDecision(False, "cannot tell which field the question asks about", 0.0)
    ex = extract_fields(doc.text)
    if isinstance(target, DerivedField):
        expected, why = expected_derived(target, ex, question)
        if expected is None or expected == UNKNOWN:
            return VerifierDecision(False, f"extraction failed: {why}", 0.0)
    else:
        if target in ex.conflicts:
            return VerifierDecision(False, f"memo states {target.value} two ways", 0.0)
        expected = ex.values.get(target)
        if expected is None:
            return VerifierDecision(False, f"{target.value} not extractable from memo", 0.0)
    if _same(target, answer, expected):
        return VerifierDecision(True, f"matches memo ({expected})", 1.0)
    return VerifierDecision(False, f"answer contradicts memo (memo: {expected})", 0.0)
