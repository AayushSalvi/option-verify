"""Phase 10: metrics match hand counts, and event-clustered CIs have the right coverage."""

import math

import numpy as np
import pandas as pd
import pytest

from optionverify.analysis.bootstrap import bootstrap_ci, bootstrap_diff, summarize
from optionverify.analysis.metrics import METRICS, all_metrics, compute, event_counts


def frame(rows):
    """rows: (event_id, correctness, answerable, support) tuples."""
    return pd.DataFrame(rows, columns=["event_id", "correctness", "answerable", "support"])


# 10 requested fields: 4 correct, 2 hallucinated, 1 correct_abstain, 1 over_abstain,
# 1 invalid_json, 1 truncated. 8 answerable, 2 unanswerable.
HAND = frame(
    [
        ("E1", "correct", True, "supported"),
        ("E1", "correct", True, "supported"),
        ("E1", "hallucinated", True, "unsupported"),
        ("E1", "correct_abstain", False, "n/a"),
        ("E1", "invalid_json", True, "n/a"),
        ("E2", "correct", True, "supported"),
        ("E2", "correct", True, "unsupported"),
        ("E2", "hallucinated", False, "supported"),
        ("E2", "over_abstain", True, "n/a"),
        ("E2", "truncated", True, "n/a"),
    ]
)


def test_metrics_match_hand_counts():
    m = all_metrics(HAND)
    assert m["coverage"] == pytest.approx(6 / 10)  # 4 correct + 2 hallucinated
    assert m["selective_risk"] == pytest.approx(2 / 6)
    assert m["hallucination_rate"] == pytest.approx(2 / 10)
    assert m["accuracy_answerable"] == pytest.approx(4 / 8)
    assert m["correct_abstention_rate"] == pytest.approx(1 / 2)
    assert m["over_abstention_rate"] == pytest.approx(1 / 8)
    assert m["unsupported_rate"] == pytest.approx(2 / 6)  # 2 unsupported of 6 answered w/ docs
    assert m["invalid_output_rate"] == pytest.approx(2 / 10)
    assert set(m) == set(METRICS)


def test_failures_stay_in_the_denominators():
    # Dropping the two parse failures would change coverage from 0.6 to 0.75.
    assert compute(HAND, "coverage") == pytest.approx(0.6)


def test_empty_denominator_is_nan_not_an_error():
    closed_book = frame([("E1", "correct", True, "n/a")])
    assert math.isnan(compute(closed_book, "unsupported_rate"))
    est = bootstrap_ci(closed_book, "unsupported_rate", B=50)
    assert math.isnan(est.point) and math.isnan(est.lo)


def test_event_counts_are_per_event():
    counts = event_counts(HAND, METRICS["coverage"])
    assert counts.loc["E1"].tolist() == [3, 5] and counts.loc["E2"].tolist() == [3, 5]


# --- bootstrap properties --------------------------------------------------------------------


def simulate(rng, n_events=36, m=5, a=2.0, b=3.0, p_shift=0.0):
    """Clustered data: each event has its own error rate p_e ~ Beta(a, b); its m rows are
    Bernoulli(p_e). The population rate is E[p_e] = a / (a + b)."""
    p = np.clip(rng.beta(a, b, n_events) + p_shift, 0, 1)
    rows = []
    for e, pe in enumerate(p):
        for bad in rng.random(m) < pe:
            rows.append((f"E{e}", "hallucinated" if bad else "correct", True, "supported"))
    return frame(rows)


def test_ci_covers_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(0)
    truth = 2.0 / (2.0 + 3.0)
    hits = 0
    sims = 200
    for i in range(sims):
        est = bootstrap_ci(simulate(rng), "hallucination_rate", B=1000, seed=i)
        hits += est.lo <= truth <= est.hi
    assert 0.90 <= hits / sims <= 0.99, hits / sims


def test_paired_difference_ci_covers_a_known_difference():
    rng = np.random.default_rng(1)
    sims, hits = 200, 0
    true_diff = 0.0  # both conditions share event-level difficulty, so the true difference is 0
    for i in range(sims):
        p = rng.beta(2, 3, 36)
        a, b = [], []
        for e, pe in enumerate(p):
            for bad in rng.random(5) < pe:
                a.append((f"E{e}", "hallucinated" if bad else "correct", True, "supported"))
            for bad in rng.random(5) < pe:
                b.append((f"E{e}", "hallucinated" if bad else "correct", True, "supported"))
        est = bootstrap_diff(frame(a), frame(b), "hallucination_rate", B=1000, seed=i)
        hits += est.lo <= true_diff <= est.hi
    assert 0.90 <= hits / sims <= 0.99, hits / sims


def test_paired_ci_is_tighter_than_unpaired_when_events_drive_the_difficulty():
    rng = np.random.default_rng(2)
    p = rng.beta(1, 1, 36)  # very heterogeneous events
    mk = lambda shift: frame(  # noqa: E731
        [
            (f"E{e}", "hallucinated" if bad else "correct", True, "supported")
            for e, pe in enumerate(np.clip(p + shift, 0, 1))
            for bad in rng.random(8) < pe
        ]
    )
    a, b = mk(0.0), mk(0.1)
    paired = bootstrap_diff(a, b, "hallucination_rate", B=2000)
    ea, eb = (
        bootstrap_ci(a, "hallucination_rate", B=2000),
        bootstrap_ci(b, "hallucination_rate", B=2000),
    )
    assert (paired.hi - paired.lo) < math.hypot(ea.hi - ea.lo, eb.hi - eb.lo)


def test_resampling_is_by_event_not_by_row():
    # Two events, all rows identical within an event: the CI must reflect only 2 clusters
    # (resamples can be {E1,E1}, {E1,E2}, {E2,E2} -> rates 0, 0.5, 1), not 100 independent rows.
    df = frame(
        [("E1", "correct", True, "supported")] * 50
        + [("E2", "hallucinated", True, "supported")] * 50
    )
    est = bootstrap_ci(df, "hallucination_rate", B=2000, seed=3)
    assert est.point == 0.5 and est.lo == 0.0 and est.hi == 1.0 and est.n_events == 2


def test_constant_data_has_a_degenerate_interval():
    df = frame([(f"E{i}", "correct", True, "supported") for i in range(10)])
    est = bootstrap_ci(df, "accuracy_answerable", B=500)
    assert (est.point, est.lo, est.hi) == (1.0, 1.0, 1.0)


def test_same_seed_same_interval_different_seed_may_differ():
    df = simulate(np.random.default_rng(5))
    a = bootstrap_ci(df, "selective_risk", B=500, seed=1)
    assert a == bootstrap_ci(df, "selective_risk", B=500, seed=1)
    assert a.point == bootstrap_ci(df, "selective_risk", B=500, seed=2).point


def test_diff_point_estimate():
    a = frame([("E1", "hallucinated", True, "supported"), ("E1", "correct", True, "supported")])
    b = frame([("E1", "correct", True, "supported"), ("E1", "correct", True, "supported")])
    est = bootstrap_diff(a, b, "hallucination_rate", B=200)
    assert est.point == pytest.approx(0.5)


def test_summarize_always_reports_coverage_next_to_risk():
    df = HAND.assign(condition=["a"] * 5 + ["b"] * 5)
    table = summarize(df, ["condition"], ["selective_risk"], B=200)
    assert set(table["metric"]) == {"coverage", "selective_risk"}
    assert set(table["condition"]) == {"a", "b"}
    assert {"point", "lo", "hi", "n_events"} <= set(table.columns)
