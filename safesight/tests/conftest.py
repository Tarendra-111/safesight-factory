from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safesight import rules
from safesight.config import PipelineConfig
from safesight.dataset import Dataset, build_dataset
from safesight.domain import (CANVAS_H, CANVAS_W, RULE_SET_VERSION, BoundingBox, SceneObject, SceneSpec,
                              scene_id_for)


def obj(oid: str, kind: str, x: int, y: int, w: int, h: int, **attrs) -> SceneObject:
    z = 0 if kind in ("zone", "exit") else 1 if kind == "spill" else 2 if kind == "sign" else 10 + y + h
    return SceneObject(oid, kind, BoundingBox(x, y, w, h), dict(attrs), z)


def make_scene(objects: list[SceneObject], seed: int = 1, margin: int = 8) -> SceneSpec:
    scene = SceneSpec(scene_id_for(objects, CANVAS_W, CANVAS_H), seed, CANVAS_W, CANVAS_H, tuple(objects), (),
                      RULE_SET_VERSION, {"difficulty": 1, "margin_px": margin, "structures": [], "occlusion": []})
    return scene.with_objects(scene.objects, relations=rules.compute_relations(scene))


def room(extra: list[SceneObject] | None = None, *, a_blocked: bool = False) -> SceneSpec:
    """A clean room: exit A (top), exit B (right), a zone, one forklift outside it, one compliant worker."""
    objs = [
        obj("exit_A", "exit", 100, 0, 76, 32, label="A", wall="top"),
        obj("exit_B", "exit", 928, 300, 32, 76, label="B", wall="right"),
        obj("zone_1", "zone", 520, 220, 260, 170, zone_type="forklift_exclusion", label="Z"),
        obj("forklift_1", "forklift", 120, 470, 92, 56, heading="E", color="yellow"),
        obj("worker_1", "worker", 300, 300, 32, 56, label="W1", helmet=True, vest=True, helmet_color="yellow",
            vest_color="orange", shirt_color="slate"),
    ]
    if a_blocked:
        objs.append(obj("pallet_1", "pallet", 106, 60, 64, 44, label="P1"))
    return make_scene(objs + (extra or []))


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    cfg = PipelineConfig(seed=20261122, task_count=60, output_dir=str(root), split="train")
    res = build_dataset(cfg, root)
    return res, Dataset.load(root)


@pytest.fixture(scope="session")
def ds(built):
    return built[1]
