"""Phase 1: configs load into typed models; config_hash is stable and sensitive to changes."""

import re

import pytest
import yaml
from pydantic import ValidationError

from conftest import CONFIGS
from optionverify.config import (
    E1Config,
    E2Config,
    E3Config,
    E4Config,
    check_model_keys,
    config_hash,
    load_experiment_config,
    load_models_config,
)
from optionverify.schemas import EvidenceLevel


@pytest.mark.parametrize(
    ("name", "cls"), [("e1", E1Config), ("e2", E2Config), ("e3", E3Config), ("e4", E4Config)]
)
def test_repo_configs_load(name, cls):
    cfg = load_experiment_config(CONFIGS / f"{name}.yaml")
    assert isinstance(cfg, cls)
    assert cfg.split == "dev"  # stays dev until the freeze


def test_e1_matches_spec():
    cfg = load_experiment_config(CONFIGS / "e1.yaml")
    assert cfg.evidence == [EvidenceLevel.NONE, EvidenceLevel.CORRECT, EvidenceLevel.CORRECT_PLUS_4]
    assert cfg.thinking == [False, True]
    assert cfg.seeds == [0, 1, 2]
    assert cfg.models == ["qwen3-8b", "qwen3-32b"]


def test_models_config_and_decoding_per_mode():
    models = load_models_config(CONFIGS / "models.yaml")
    assert models.models["qwen3-8b"].name == "Qwen/Qwen3-8B"
    off, on = models.decoding_for(False), models.decoding_for(True)
    assert (off.temperature, off.top_p, off.top_k, off.max_tokens) == (0.7, 0.8, 20, 1024)
    assert (on.temperature, on.top_p, on.top_k, on.max_tokens) == (0.6, 0.95, 20, 8192)


@pytest.mark.parametrize("name", ["e1", "e2", "e4"])
def test_experiment_models_exist_in_models_yaml(name):
    models = load_models_config(CONFIGS / "models.yaml")
    check_model_keys(load_experiment_config(CONFIGS / f"{name}.yaml"), models)


def _revalidated(cfg, **changes):
    """Copy a config with changes, going through validation (model_copy would skip it)."""
    return type(cfg).model_validate({**cfg.model_dump(), **changes})


def test_unknown_model_key_raises():
    models = load_models_config(CONFIGS / "models.yaml")
    cfg = _revalidated(load_experiment_config(CONFIGS / "e1.yaml"), models=["gpt-x"])
    with pytest.raises(ValueError, match="gpt-x"):
        check_model_keys(cfg, models)


# --------------------------------------------------------------------------- hashing


def test_config_hash_is_stable_sha256():
    a = load_experiment_config(CONFIGS / "e1.yaml")
    b = load_experiment_config(CONFIGS / "e1.yaml")
    assert re.fullmatch(r"[0-9a-f]{64}", config_hash(a))
    assert config_hash(a) == config_hash(b)


def test_config_hash_changes_with_any_value():
    cfg = load_experiment_config(CONFIGS / "e1.yaml")
    assert config_hash(cfg) != config_hash(_revalidated(cfg, seeds=[0, 1]))
    assert config_hash(cfg) != config_hash(_revalidated(cfg, split="test"))


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})


# --------------------------------------------------------------------------- bad configs


def _write(tmp_path, data):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def _e1(**changes):
    data = yaml.safe_load((CONFIGS / "e1.yaml").read_text(encoding="utf-8"))
    data.update(changes)
    return data


@pytest.mark.parametrize(
    "data",
    [
        _e1(typo_key=1),  # unknown key
        _e1(experiment="e9"),  # unknown experiment
        _e1(split="train"),
        _e1(evidence=["none", "correct+5"]),
        _e1(seeds=[0, 0, 1]),  # duplicate grid value
        _e1(models=[]),
        _e1(n_distractors=3),  # correct+4 needs 4 distractors
        _e1(concurrency=0),
    ],
)
def test_bad_experiment_config_raises(tmp_path, data):
    with pytest.raises(ValidationError):
        load_experiment_config(_write(tmp_path, data))


def test_e2_rejects_bad_probe_and_fields(tmp_path):
    base = yaml.safe_load((CONFIGS / "e2.yaml").read_text(encoding="utf-8"))
    bad_probe = {**base, "probe": {**base["probe"], "stable_min_agree": 6}}
    bad_field = {**base, "perturb_fields": ["new_multiplier"]}
    for data in (bad_probe, bad_field):
        with pytest.raises(ValidationError):
            load_experiment_config(_write(tmp_path, data))


def test_e3_rejects_no_document_condition(tmp_path):
    base = yaml.safe_load((CONFIGS / "e3.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ValidationError, match="none"):
        load_experiment_config(_write(tmp_path, {**base, "evidence": ["none", "correct"]}))


def test_models_yaml_requires_decoding(tmp_path):
    p = _write(tmp_path, {"qwen3-8b": {"name": "Qwen/Qwen3-8B", "base_url": "http://x/v1"}})
    with pytest.raises(ValidationError):
        load_models_config(p)
