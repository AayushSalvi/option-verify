"""Apply verifier verdicts to scored answers (E3). Reads the scored frame, which carries the
answer key's verdict for each question; verifiers themselves never saw it.

A withheld answer becomes UNKNOWN, so it is scored as an abstention: `over_abstain` if the
question was answerable, `correct_abstain` if not. Invalid / truncated rows are untouched.
"""

from __future__ import annotations

import pandas as pd

from optionverify.schemas import UNKNOWN
from optionverify.schemas import CorrectnessLabel as C
from optionverify.schemas import SupportLabel as S
from optionverify.verify.run import KEY

_ANSWERED = {C.CORRECT.value, C.HALLUCINATED.value}


def apply_verdicts(scored: pd.DataFrame, verdicts: pd.DataFrame) -> pd.DataFrame:
    """Long frame: one row per (answer, verifier) with `correctness_before`, `keep`, and the
    post-verification `correctness`, `answer` and `support`."""
    merged = scored.merge(verdicts, on=KEY, how="inner", validate="one_to_many")
    merged["correctness_before"] = merged["correctness"]
    withheld = ~merged["keep"] & merged["correctness_before"].isin(_ANSWERED)
    merged.loc[withheld, "correctness"] = merged.loc[withheld, "answerable"].map(
        lambda a: C.OVER_ABSTAIN.value if a else C.CORRECT_ABSTAIN.value
    )
    merged.loc[withheld, "answer"] = f'"{UNKNOWN}"'
    merged.loc[withheld, "support"] = S.NA.value
    merged["withheld"] = withheld
    return merged
