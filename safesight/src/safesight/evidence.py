"""Which objects (and which parts of them) must be visible for a task to be answerable.

Shared by the task factory (to pick answerable targets) and the validator (to verify them).
The plan's rule: fully or partially occluded *evidence* never yields an accepted task.
Occlusion is still a real variation dimension: it appears on non-evidence objects.
"""
from __future__ import annotations

from typing import Any

from . import rules
from .domain import VIS_EVIDENCE_MIN, SceneSpec

ZONE_MIN_VISIBLE = 0.6        # the zone legitimately sits under the objects standing in it
LABEL_MIN_VISIBLE = 0.9       # a label a question refers to must be readable
WORKER_PARTS = ("head", "torso", "legs")


def evidence_spec(scene: SceneSpec, capability: str, params: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """Map object_id -> parts that must be visible. ``("*",)`` means every non-label part."""
    spec: dict[str, tuple[str, ...]] = {}

    def need(oid: str, parts: tuple[str, ...] = ("*",), label: bool = False) -> None:
        cur = set(spec.get(oid, ()))
        cur.update(parts)
        if label:
            cur.add("label")
        spec[oid] = tuple(sorted(cur))

    def exit_evidence(lab: str, tol: int = 0, removed: tuple[str, ...] = ()) -> None:
        ex = rules.exit_object(scene, lab)
        need(ex.object_id, ("*",), label=True)
        for oid in rules.obstacles_in_corridor(scene, lab, tol, removed):
            need(oid)

    def route_evidence(worker_label: str, exits: list[str]) -> None:
        w = rules.worker_object(scene, worker_label)
        need(w.object_id, ("*",), label=True)
        need(rules.zone_object(scene).object_id)
        for ex in exits:
            need(rules.exit_object(scene, ex).object_id, ("*",), label=True)
        for o in scene.objects:                       # every route obstacle shapes the answer
            if o.kind in rules.ROUTE_OBSTACLES:
                need(o.object_id)

    if capability == "count_visible":
        for o in scene.of_kind(str(params["kind"])):
            need(o.object_id)
    elif capability == "attribute":
        w = rules.worker_object(scene, str(params["worker"]))
        need(w.object_id, ("head", "torso"), label=True)
    elif capability == "relation":
        sub = params["subtype"]
        if sub == "worker_in_zone":
            need(rules.worker_object(scene, str(params["worker"])).object_id, ("*",), label=True)
            need(rules.zone_object(scene).object_id)
        elif sub == "any_forklift_in_zone":
            need(rules.zone_object(scene).object_id)
            for f in scene.of_kind("forklift"):
                need(f.object_id)
        elif sub == "pallet_in_corridor":
            need(rules.pallet_object(scene, str(params["pallet"])).object_id, ("*",), label=True)
            need(rules.exit_object(scene, str(params["exit"])).object_id, ("*",), label=True)
        elif sub == "exit_obstructed":
            exit_evidence(str(params["exit"]))
    elif capability == "comparison":
        for lab in ("A", "B"):
            exit_evidence(lab)
    elif capability == "hazard_rule":
        need(rules.zone_object(scene).object_id)
        for w in scene.of_kind("worker"):
            need(w.object_id, ("*",))
        for f in scene.of_kind("forklift"):
            need(f.object_id)
        for lab in rules.exit_labels(scene):
            exit_evidence(lab)
    elif capability == "reachability":
        exits = [str(params["exit"])] if params["mode"] == "bool" else rules.exit_labels(scene)
        route_evidence(str(params["worker"]), exits)
    elif capability == "counterfactual":
        v = params["variant"]
        removed = (rules.pallet_object(scene, str(params["remove"])).object_id,) if "remove" in params else ()
        if removed:
            need(removed[0], ("*",), label=True)
        if v == "route":
            route_evidence(str(params["worker"]), [str(params["exit"])])
        elif v == "exit":
            exit_evidence(str(params["exit"]))
        elif v == "ppe":
            need(rules.zone_object(scene).object_id)
            for w in scene.of_kind("worker"):
                need(w.object_id, ("*",))
            for f in scene.of_kind("forklift"):
                need(f.object_id)
            for lab in rules.exit_labels(scene):
                exit_evidence(lab)
    return spec


def check_visibility(spec: dict[str, tuple[str, ...]], vis: dict[str, dict[str, float]],
                     scene: SceneSpec) -> list[str]:
    """Return ``evidence_not_visible:...`` / ``label_not_visible:...`` errors (empty when fine)."""
    errors: list[str] = []
    for oid, parts in spec.items():
        v = vis.get(oid)
        if v is None:
            errors.append(f"evidence_not_visible:{oid}:missing")
            continue
        kind = scene.get(oid).kind
        threshold = ZONE_MIN_VISIBLE if kind == "zone" else VIS_EVIDENCE_MIN
        for part in parts:
            if part == "label":
                if v.get("label", 0.0) < LABEL_MIN_VISIBLE:
                    errors.append(f"label_not_visible:{oid}")
                continue
            frac = v.get("__all__", 0.0) if part == "*" else v.get(part, 0.0)
            if frac < threshold:
                errors.append(f"evidence_not_visible:{oid}:{part}:{frac:.2f}")
    return errors


def evidence_ids(spec: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    return tuple(sorted(spec))
