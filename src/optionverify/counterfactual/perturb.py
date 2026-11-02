"""Make internally consistent edits to a memo field.

Phase 13. Spec: EXPERIMENTS.md E2, DATA.md section 6.

TODO
- Perturb adjustment_ratio, new_deliverable_shares, or effective_date at a small and a
  large magnitude.
- Change every mention of the value AND every dependent term (e.g. a ratio change also
  updates the strike divisor and contract count).
- Write data/counterfactual/{event_id}/{variant_id}.txt and index.jsonl (authentic: false),
  and counterfactual answers to data/counterfactual/answers.jsonl.

Done when: a test shows no original value remains for the edited field and dependent
terms are updated.
"""
