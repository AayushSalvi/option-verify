"""Support check (docs/EVALUATION.md section 2). The matching logic lives in
optionverify.textmatch so verifiers and the agent can use it without importing scoring/."""

from optionverify.textmatch import (  # noqa: F401
    THRESHOLD,
    is_supported,
    quote_in_document,
    value_in_quote,
)
