"""Gold-label tooling. Phase 4.

Commands: `ov gold-template E007` (blank annotation JSON, all fields value: null),
`ov validate-gold`, `ov gold-agreement`, `ov gold-merge E007` (final reconciled file).
Two annotators per event write data/gold/annotations/{event_id}.{annotator}.json;
the reconciled result is data/gold/{event_id}.json.
"""
