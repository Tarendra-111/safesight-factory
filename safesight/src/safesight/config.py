"""Pipeline configuration: strict YAML loader that fails closed on unknown keys."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .domain import (BASIC_CAPABILITIES, CAPABILITIES, COMPOSITE_CAPABILITIES, DEFAULT_MARGIN,
                     ContractError)

SPLITS = ("train", "heldout", "all")


@dataclass(frozen=True)
class PipelineConfig:
    seed: int = 20261122
    task_count: int = 50
    difficulties: tuple[int, ...] = (1, 2, 3, 4)
    profiles: tuple[str, ...] = ("warehouse_safety",)
    capabilities: tuple[str, ...] = CAPABILITIES
    renderer: str = "svg"
    adapter: str = "random"
    output_dir: str = "artifacts/demo"
    split: str = "all"                 # which question-template pool to draw from
    margin_px: int = DEFAULT_MARGIN    # decision-robustness margin
    max_probes: int = 4                # diagnostic probes per composite task
    pair_share: float = 0.25           # fraction of tasks that come from counterfactual pairs
    control_share: float = 0.35        # fraction of pairs that are no-change controls

    def __post_init__(self) -> None:
        if self.task_count < 1:
            raise ContractError("task_count must be >= 1")
        if not self.difficulties or any(d not in (1, 2, 3, 4) for d in self.difficulties):
            raise ContractError("difficulties must be a non-empty subset of 1..4")
        if not self.capabilities or any(c not in CAPABILITIES for c in self.capabilities):
            raise ContractError(f"capabilities must be a non-empty subset of {CAPABILITIES}")
        if self.profiles != ("warehouse_safety",):
            raise ContractError("only the 'warehouse_safety' profile is available")
        if self.renderer not in ("svg", "png"):
            raise ContractError("renderer must be 'svg' or 'png'")
        if self.split not in SPLITS:
            raise ContractError(f"split must be one of {SPLITS}")
        if not 1 <= self.margin_px <= 12:
            raise ContractError("margin_px must be within 1..12")
        if not 0 <= self.max_probes <= 6:
            raise ContractError("max_probes must be within 0..6")
        if not 0.0 <= self.pair_share <= 0.6 or not 0.0 <= self.control_share <= 1.0:
            raise ContractError("pair_share must be within 0..0.6 and control_share within 0..1")

    @property
    def basic(self) -> tuple[str, ...]:
        return tuple(c for c in self.capabilities if c in BASIC_CAPABILITIES)

    @property
    def composite(self) -> tuple[str, ...]:
        return tuple(c for c in self.capabilities if c in COMPOSITE_CAPABILITIES)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: (list(getattr(self, f.name)) if isinstance(getattr(self, f.name), tuple)
                         else getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PipelineConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ContractError(f"unknown config keys: {sorted(unknown)}")
        kw: dict[str, Any] = dict(d)
        for key in ("difficulties", "profiles", "capabilities"):
            if key in kw:
                kw[key] = tuple(kw[key])
        return cls(**kw)


def load_config(path: Path | str) -> PipelineConfig:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ContractError("config root must be a mapping")
    return PipelineConfig.from_dict(data)
