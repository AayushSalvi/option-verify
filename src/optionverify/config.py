"""Load YAML configs into typed pydantic models, and hash them.

Phase 1.

TODO
- Load configs/e1.yaml ... e4.yaml into a typed experiment config.
- Load configs/models.yaml (endpoints + decoding per thinking mode).
- config_hash(cfg) = sha256 of the canonical JSON (sorted keys). Every run output logs
  this hash, so any run can be reproduced from (config, seed).
"""
