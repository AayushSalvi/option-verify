"""V3 (optional E3 checker): MiniCheck on cached E1 answers.

`minicheck` scores each asserted answer against the memo it cites and never sees a label; the
threshold is calibrated on dev and applied to test in analysis/v3_report.py. This package sits
outside verify/ on purpose: verify/ (including its minicheck.py stub) is frozen by `freeze-v1`.
"""
