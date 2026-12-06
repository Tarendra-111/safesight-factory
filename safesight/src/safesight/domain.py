"""Typed contracts shared by every SafeSight component.

Everything here is JSON-compatible: ``to_dict`` / ``from_dict`` round-trip exactly,
and hashes are computed over canonical JSON so they are stable across runs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Any, Literal

# --------------------------------------------------------------------------- #
# Layout constants: the single source of truth for scene geometry (pixels).
# --------------------------------------------------------------------------- #
CANVAS_W = 960
CANVAS_H = 640
WALL = 32                      # wall band thickness
DOOR_W = 76                    # exit door width
CORRIDOR_DEPTH = 96            # clearance area depth in front of an exit
CORRIDOR_PAD = 8               # clearance area is wider than the door by this much per side
WORKER_W, WORKER_H = 32, 56
FORKLIFT_LONG, FORKLIFT_SHORT = 92, 56
PALLET_LONG, PALLET_SHORT = 64, 44
CART_W, CART_H = 48, 36
SPILL_W, SPILL_H = 64, 40
SIGN_SIZE = 26
GRID = 8                       # route-planning cell size
WORKER_RADIUS = 16             # half a worker width: route obstacles are inflated by this
DEFAULT_MARGIN = 8             # decision-robustness margin in pixels (fail-closed)
VIS_EVIDENCE_MIN = 0.95        # evidence parts must be at least this visible
VIS_COUNT_MIN = 0.5            # an object counts as "visible" above this fraction

RULE_SET_VERSION = "warehouse_v1"
PROMPT_VERSION = "p1"
RENDERER_VERSION = "svgpil-1"

Kind = Literal["worker", "forklift", "pallet", "cart", "exit", "spill", "zone", "sign"]
Capability = Literal[
    "count_visible", "attribute", "relation", "comparison",
    "hazard_rule", "reachability", "counterfactual",
]
AnswerType = Literal["integer", "boolean", "label", "json"]

KINDS: tuple[str, ...] = ("worker", "forklift", "pallet", "cart", "exit", "spill", "zone", "sign")
CAPABILITIES: tuple[str, ...] = (
    "count_visible", "attribute", "relation", "comparison",
    "hazard_rule", "reachability", "counterfactual",
)
ANSWER_TYPES: tuple[str, ...] = ("integer", "boolean", "label", "json")
BASIC_CAPABILITIES = ("count_visible", "attribute", "relation", "comparison")
COMPOSITE_CAPABILITIES = ("hazard_rule", "reachability", "counterfactual")
LAYER_OF: dict[str, str] = {
    "count_visible": "perception", "attribute": "perception",
    "relation": "spatial", "comparison": "spatial",
    "hazard_rule": "reasoning", "reachability": "reasoning", "counterfactual": "reasoning",
}
ROLES = ("standalone", "composite", "probe")
PAIR_ROLES = (None, "base", "flip", "control")
LABELS = ("A", "B", "BOTH", "NEITHER")


class ContractError(ValueError):
    """Raised when a contract is built with invalid data."""


# --------------------------------------------------------------------------- #
# Canonical serialisation helpers
# --------------------------------------------------------------------------- #
def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def derive_seed(*parts: Any) -> int:
    """Stable 48-bit seed from arbitrary parts (never uses Python's salted hash())."""
    return int(sha256_hex(":".join(str(p) for p in parts))[:12], 16)


# --------------------------------------------------------------------------- #
# Scene contracts
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ContractError(f"bounding box must have positive size: {self}")

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    def rect(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BoundingBox":
        return cls(int(d["x"]), int(d["y"]), int(d["width"]), int(d["height"]))

    @classmethod
    def from_rect(cls, r: tuple[int, int, int, int]) -> "BoundingBox":
        return cls(r[0], r[1], r[2] - r[0], r[3] - r[1])


@dataclass(frozen=True)
class SceneObject:
    object_id: str
    kind: str
    bbox: BoundingBox
    attributes: dict[str, Any]
    z_index: int

    def __post_init__(self) -> None:
        if not self.object_id:
            raise ContractError("object_id must be non-empty")
        if self.kind not in KINDS:
            raise ContractError(f"unknown object kind: {self.kind!r}")

    @property
    def label(self) -> str:
        return str(self.attributes.get("label", ""))

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id, "kind": self.kind, "bbox": self.bbox.to_dict(),
            "attributes": dict(self.attributes), "z_index": self.z_index,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SceneObject":
        return cls(d["object_id"], d["kind"], BoundingBox.from_dict(d["bbox"]),
                   dict(d.get("attributes", {})), int(d["z_index"]))


@dataclass(frozen=True)
class SceneSpec:
    scene_id: str
    seed: int
    width: int
    height: int
    objects: tuple[SceneObject, ...]
    relations: tuple[dict[str, str], ...]
    rule_set_version: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scene_id:
            raise ContractError("scene_id must be non-empty")
        if self.width <= 0 or self.height <= 0:
            raise ContractError("scene dimensions must be positive")

    # -- lookups ---------------------------------------------------------- #
    def get(self, object_id: str) -> SceneObject:
        for o in self.objects:
            if o.object_id == object_id:
                return o
        raise KeyError(object_id)

    def of_kind(self, kind: str) -> list[SceneObject]:
        return [o for o in self.objects if o.kind == kind]

    def by_label(self, kind: str, label: str) -> SceneObject | None:
        for o in self.objects:
            if o.kind == kind and o.attributes.get("label") == label:
                return o
        return None

    def with_objects(self, objects: tuple[SceneObject, ...] | list[SceneObject], **changes: Any) -> "SceneSpec":
        return replace(self, objects=tuple(objects), **changes)

    # -- serialisation ---------------------------------------------------- #
    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id, "seed": self.seed, "width": self.width, "height": self.height,
            "objects": [o.to_dict() for o in self.objects],
            "relations": [dict(r) for r in self.relations],
            "rule_set_version": self.rule_set_version,
            "metadata": json.loads(canonical_json(self.metadata)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SceneSpec":
        return cls(
            scene_id=d["scene_id"], seed=int(d["seed"]), width=int(d["width"]), height=int(d["height"]),
            objects=tuple(SceneObject.from_dict(o) for o in d["objects"]),
            relations=tuple(dict(r) for r in d.get("relations", [])),
            rule_set_version=d["rule_set_version"], metadata=dict(d.get("metadata", {})),
        )

    def content_hash(self) -> str:
        return sha256_hex(canonical_json(self.to_dict()))


def scene_id_for(objects: list[SceneObject] | tuple[SceneObject, ...], width: int, height: int,
                 rule_set_version: str = RULE_SET_VERSION) -> str:
    """Content-addressed scene id: identical layouts always share an id."""
    payload = canonical_json({
        "w": width, "h": height, "rs": rule_set_version,
        "objects": [o.to_dict() for o in sorted(objects, key=lambda o: o.object_id)],
    })
    return "sc-" + sha256_hex(payload)[:10]


# --------------------------------------------------------------------------- #
# Task / evaluation contracts
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    scene_id: str
    capability: str
    question: str
    answer_type: str
    reference_answer: Any
    evidence_object_ids: tuple[str, ...]
    difficulty: int
    counterfactual_group: str | None = None
    # --- extensions beyond the minimal contract ---------------------------------
    params: dict[str, Any] = field(default_factory=dict)
    template_id: str = "a"
    hops: int = 1
    layer: str = "perception"
    role: str = "standalone"
    probe_ids: tuple[str, ...] = ()
    pair_role: str | None = None
    heldout: bool = False

    def __post_init__(self) -> None:
        if not self.task_id or not self.scene_id:
            raise ContractError("task_id and scene_id must be non-empty")
        if self.capability not in CAPABILITIES:
            raise ContractError(f"unknown capability: {self.capability!r}")
        if self.answer_type not in ANSWER_TYPES:
            raise ContractError(f"unknown answer type: {self.answer_type!r}")
        if self.role not in ROLES:
            raise ContractError(f"unknown role: {self.role!r}")
        if self.pair_role not in PAIR_ROLES:
            raise ContractError(f"unknown pair role: {self.pair_role!r}")
        if not isinstance(self.difficulty, int) or isinstance(self.difficulty, bool) or self.difficulty < 1:
            raise ContractError("difficulty must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "scene_id": self.scene_id, "capability": self.capability,
            "question": self.question, "answer_type": self.answer_type,
            "reference_answer": self.reference_answer,
            "evidence_object_ids": list(self.evidence_object_ids), "difficulty": self.difficulty,
            "counterfactual_group": self.counterfactual_group, "params": json.loads(canonical_json(self.params)),
            "template_id": self.template_id, "hops": self.hops, "layer": self.layer, "role": self.role,
            "probe_ids": list(self.probe_ids), "pair_role": self.pair_role, "heldout": self.heldout,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskSpec":
        return cls(
            task_id=d["task_id"], scene_id=d["scene_id"], capability=d["capability"], question=d["question"],
            answer_type=d["answer_type"], reference_answer=d["reference_answer"],
            evidence_object_ids=tuple(d.get("evidence_object_ids", [])), difficulty=int(d["difficulty"]),
            counterfactual_group=d.get("counterfactual_group"), params=dict(d.get("params", {})),
            template_id=d.get("template_id", "a"), hops=int(d.get("hops", 1)), layer=d.get("layer", "perception"),
            role=d.get("role", "standalone"), probe_ids=tuple(d.get("probe_ids", [])),
            pair_role=d.get("pair_role"), heldout=bool(d.get("heldout", False)),
        )

    def answer_hash(self) -> str:
        return sha256_hex(canonical_json({"t": self.task_id, "a": self.reference_answer}))


@dataclass(frozen=True)
class ValidationResult:
    task_id: str
    valid: bool
    checks: dict[str, bool]
    errors: tuple[str, ...]            # short, stable error codes
    details: tuple[str, ...] = ()      # human-readable specifics for each error

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "valid": self.valid, "checks": dict(self.checks),
                "errors": list(self.errors), "details": list(self.details)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ValidationResult":
        return cls(d["task_id"], bool(d["valid"]), dict(d["checks"]), tuple(d.get("errors", [])),
                   tuple(d.get("details", [])))


@dataclass(frozen=True)
class ModelResponse:
    task_id: str
    raw_text: str
    normalized_answer: Any
    latency_ms: int
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "raw_text": self.raw_text,
                "normalized_answer": self.normalized_answer, "latency_ms": self.latency_ms,
                "error": self.error}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelResponse":
        return cls(d["task_id"], d.get("raw_text", ""), d.get("normalized_answer"),
                   int(d.get("latency_ms", 0)), d.get("error"))


@dataclass(frozen=True)
class ScoreResult:
    task_id: str
    correct: bool
    partial: float
    reason_code: str
    normalized_answer: Any
    direction: str | None = None   # false_positive / false_negative / over_count / under_count ...

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "correct": self.correct, "partial": self.partial,
                "reason_code": self.reason_code, "normalized_answer": self.normalized_answer,
                "direction": self.direction}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScoreResult":
        return cls(d["task_id"], bool(d["correct"]), float(d["partial"]), d["reason_code"],
                   d.get("normalized_answer"), d.get("direction"))
