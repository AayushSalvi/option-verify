"""Load YAML configs into typed pydantic models, and hash them for run provenance.

Every run output records `config_hash(cfg)`, so any run is reproducible from (config, seed).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from optionverify.schemas import PERTURBABLE_FIELDS, EvidenceLevel, FieldName, Split


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _require_unique(name: str, values: list[Any]) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicates: {values}")


# --------------------------------------------------------------------------- models.yaml


class Decoding(_Frozen):
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    top_k: int = Field(gt=0)
    max_tokens: int = Field(gt=0)


class DecodingModes(_Frozen):
    think_off: Decoding
    think_on: Decoding


class ModelEndpoint(_Frozen):
    name: str = Field(min_length=1)  # HF checkpoint, e.g. Qwen/Qwen3-8B
    base_url: str = Field(min_length=1)


class ModelsConfig(_Frozen):
    models: dict[str, ModelEndpoint] = Field(min_length=1)
    decoding: DecodingModes

    def decoding_for(self, think: bool) -> Decoding:
        """Decoding is fixed per thinking mode: mode and decoding always change together."""
        return self.decoding.think_on if think else self.decoding.think_off


# --------------------------------------------------------------------------- experiments


class _ExperimentBase(_Frozen):
    split: Split
    concurrency: int = Field(default=32, gt=0)


class _GenerationBase(_ExperimentBase):
    models: list[str] = Field(min_length=1)  # keys into configs/models.yaml
    thinking: list[bool] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_grid_values(self) -> _GenerationBase:
        for name in ("models", "thinking", "seeds"):
            _require_unique(name, getattr(self, name))
        return self


class E1Config(_GenerationBase):
    experiment: Literal["e1"]
    evidence: list[EvidenceLevel] = Field(min_length=1)
    n_distractors: int = Field(default=4, ge=1)
    prompt_system: str
    prompt_user: str
    closed_book_system: str

    @model_validator(mode="after")
    def _distractors_match_level(self) -> E1Config:
        _require_unique("evidence", self.evidence)
        if EvidenceLevel.CORRECT_PLUS_4 in self.evidence and self.n_distractors != 4:
            raise ValueError("evidence level 'correct+4' requires n_distractors = 4")
        return self


class ProbeConfig(_Frozen):
    """E2 closed-book probe: a stable prior is the same answer in >= stable_min_agree samples."""

    thinking: bool = False
    seeds: list[int] = Field(min_length=1)
    stable_min_agree: int = Field(gt=0)

    @model_validator(mode="after")
    def _threshold_fits(self) -> ProbeConfig:
        _require_unique("probe.seeds", self.seeds)
        if self.stable_min_agree > len(self.seeds):
            raise ValueError("probe.stable_min_agree cannot exceed the number of probe seeds")
        return self


class E2Config(_GenerationBase):
    experiment: Literal["e2"]
    conditions: list[Literal["authentic", "small", "large"]] = Field(min_length=1)
    perturb_fields: list[FieldName] = Field(min_length=1)
    probe: ProbeConfig
    prompt_system: str
    prompt_user: str
    closed_book_system: str

    @model_validator(mode="after")
    def _perturbable(self) -> E2Config:
        _require_unique("conditions", self.conditions)
        bad = [f.value for f in self.perturb_fields if f not in PERTURBABLE_FIELDS]
        if bad:
            raise ValueError(f"E2 cannot perturb {bad}")
        return self


class E3Config(_ExperimentBase):
    experiment: Literal["e3"]
    source_experiment: Literal["e1"] = "e1"  # verifies cached E1 outputs; no regeneration
    evidence: list[EvidenceLevel] = Field(min_length=1)
    verifiers: list[Literal["v0", "v1", "v2", "v3"]] = Field(min_length=1)
    quote_match_threshold: float = Field(default=90, ge=0, le=100)
    e2_crosscheck: bool = True

    @model_validator(mode="after")
    def _needs_documents(self) -> E3Config:
        if EvidenceLevel.NONE in self.evidence:
            raise ValueError("E3 verifies with-document conditions only; remove 'none'")
        return self


class E4Config(_GenerationBase):
    experiment: Literal["e4"]
    evidence: list[EvidenceLevel] = Field(min_length=1)
    prompts: dict[str, str] = Field(min_length=1)  # prompt name -> system prompt file
    prompt_user: str


class FaithEvalConfig(_GenerationBase):
    """Optional: a FaithEval subset through the E1 harness (data/faitheval/items.jsonl)."""

    experiment: Literal["faitheval"]
    prompt_system: str
    prompt_user: str


ExperimentConfig = Annotated[
    E1Config | E2Config | E3Config | E4Config | FaithEvalConfig,
    Field(discriminator="experiment"),
]
_experiment_adapter: TypeAdapter[ExperimentConfig] = TypeAdapter(ExperimentConfig)


# --------------------------------------------------------------------------- loading


def load_yaml(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return data


def load_experiment_config(
    path: str | Path,
) -> E1Config | E2Config | E3Config | E4Config | FaithEvalConfig:
    """Load configs/e*.yaml; the `experiment` key picks the config type."""
    return _experiment_adapter.validate_python(load_yaml(path))


def load_models_config(path: str | Path) -> ModelsConfig:
    """Load configs/models.yaml: model keys at the top level, plus a `decoding` block."""
    raw = load_yaml(path)
    decoding = raw.pop("decoding", None)
    return ModelsConfig(models=raw, decoding=decoding)


def check_model_keys(exp: BaseModel, models: ModelsConfig) -> None:
    """Raise if an experiment refers to a model key that models.yaml doesn't define."""
    unknown = [m for m in getattr(exp, "models", []) if m not in models.models]
    if unknown:
        raise ValueError(f"unknown model keys {unknown}; defined: {sorted(models.models)}")


# --------------------------------------------------------------------------- hashing


def canonical_json(obj: BaseModel | dict[str, Any]) -> str:
    """JSON with sorted keys and no whitespace, so equal configs serialize identically."""
    data = obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_hash(obj: BaseModel | dict[str, Any]) -> str:
    """sha256 hex digest of the canonical JSON form."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
