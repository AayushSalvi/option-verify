"""Event-clustered bootstrap.

Phase 10. Spec: EVALUATION.md section 4.

TODO
- Resample EVENTS with replacement (carrying all their questions/seeds/variants),
  recompute the metric, B = 10,000, take the 2.5 / 97.5 percentiles.
- Paired differences: compute the condition difference inside each resample.

Done when: on simulated clustered data, 95% CIs cover the truth in ~90-99% of 200 runs.
"""
