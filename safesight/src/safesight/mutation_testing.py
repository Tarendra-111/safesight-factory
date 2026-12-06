"""Mutation testing for the validator.

A validator that never rejects anything would also "pass" every honest task, so passing tasks proves
little. Here we inject deliberate defects into real, accepted tasks (wrong answers, occluded evidence,
leaked ids, boundary-hugging layouts, tampered images, ...) and check that the validator rejects each
one *for the expected reason*. A defect the validator misses is a surviving mutant, i.e. a real gap.

Each mutation is built so that only the intended check can fire (for example, the near-boundary
mutation also updates the stored answer so that nothing but the margin check can catch it).
"""
from __future__ import annotations

import json
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from . import renderer, rules
from . import validator as val
from .dataset import Dataset
from .domain import BoundingBox, SceneObject, SceneSpec, TaskSpec

Case = tuple[SceneSpec, TaskSpec, "renderer.RenderArtifact | None"]


@dataclass(frozen=True)
class Mutation:
    name: str
    description: str
    expect: tuple[str, ...]                       # validator error codes that count as a kill
    build: Callable[[Dataset, TaskSpec, SceneSpec, Path], Case | None]


def _with_objects(scene: SceneSpec, objects: list[SceneObject]) -> SceneSpec:
    s = replace(scene, objects=tuple(objects))
    return s.with_objects(s.objects, relations=rules.compute_relations(s))


def _replace_obj(scene: SceneSpec, oid: str, **changes: Any) -> SceneSpec:
    objs = []
    for o in scene.objects:
        if o.object_id == oid:
            o = SceneObject(o.object_id, o.kind, changes.get("bbox", o.bbox), changes.get("attributes", o.attributes), o.z_index)
        objs.append(o)
    return _with_objects(scene, objs)


def _flip(a: Any) -> Any:
    if isinstance(a, bool):
        return not a
    if isinstance(a, int):
        return a + 1
    if isinstance(a, str):
        return {"A": "B", "B": "A", "BOTH": "NEITHER", "NEITHER": "BOTH"}[a]
    return {"unsafe": not a["unsafe"], "violations": [] if a["unsafe"] else ["MISSING_PPE"]}


def _worker_zone_task(t: TaskSpec) -> bool:
    return t.capability == "relation" and t.params.get("subtype") == "worker_in_zone"


def m_wrong_answer(ds, t, s, tmp):
    return s, replace(t, reference_answer=_flip(t.reference_answer)), None


def m_type_swap(ds, t, s, tmp):
    other = "integer" if t.answer_type != "integer" else "boolean"
    return s, replace(t, answer_type=other), None


def m_drop_evidence(ds, t, s, tmp):
    return (s, replace(t, evidence_object_ids=t.evidence_object_ids[1:]), None) if t.evidence_object_ids else None


def m_ghost_evidence(ds, t, s, tmp):
    return s, replace(t, evidence_object_ids=t.evidence_object_ids + ("ghost_object",)), None


def m_leak_id(ds, t, s, tmp):
    return s, replace(t, question=t.question + f" (hint: {s.objects[0].object_id})"), None


def m_leak_coordinates(ds, t, s, tmp):
    return s, replace(t, question=t.question + " The target is near 480 pixels from the left."), None


def m_bad_difficulty(ds, t, s, tmp):
    return s, replace(t, difficulty=9), None


def m_occlude_evidence(ds, t, s, tmp):
    target = next((s.get(i) for i in t.evidence_object_ids
                   if s.get(i).kind in ("worker", "forklift", "pallet", "cart", "spill")), None)
    if target is None:
        return None
    r = target.bbox
    x0, y0 = max(0, r.x - 4), max(0, r.y - 20)
    cover = SceneObject("pallet_900", "pallet", BoundingBox(x0, y0, min(s.width - x0, r.width + 8), min(s.height - y0, r.height + 24)),
                        {"label": "P99"}, 100000)
    return _with_objects(s, list(s.objects) + [cover]), t, None


def _move_worker(s: SceneSpec, t: TaskSpec, x: int, y: int) -> Case:
    w = rules.worker_object(s, str(t.params["worker"]))
    s2 = _replace_obj(s, w.object_id, bbox=BoundingBox(x, y, w.bbox.width, w.bbox.height))
    ans = rules.derive_answer(s2, t.capability, t.params)          # keep the stored answer truthful at tol=0
    return s2, replace(t, reference_answer=ans), None


def m_straddle(ds, t, s, tmp):
    if not _worker_zone_task(t):
        return None
    z = rules.rect_of(rules.zone_object(s))
    return _move_worker(s, t, z[0] - 16, z[1] + 20)


def m_boundary_nudge(ds, t, s, tmp):
    if not _worker_zone_task(t):
        return None
    z = rules.rect_of(rules.zone_object(s))
    return _move_worker(s, t, z[0] + 40, z[3] - 3 - 56)             # feet 3 px inside the border


def m_duplicate_label(ds, t, s, tmp):
    if "worker" not in t.params:
        return None
    label = str(t.params["worker"])
    other = next((o for o in s.of_kind("worker") if o.label != label), None)
    if other is None:
        return None
    attrs = dict(other.attributes)
    attrs["label"] = label
    return _replace_obj(s, other.object_id, attributes=attrs), t, None


def m_tamper_image(ds, t, s, tmp):
    art = ds.artifact(t.scene_id)
    img = Image.open(art.png_path).convert("RGB")
    img.putpixel((500, 500), (1, 2, 3))
    out = tmp / f"{t.scene_id}_tampered.png"
    img.save(out)
    return s, t, renderer.RenderArtifact(art.path, out, art.svg_path, art.renderer_version, art.sha256, art.png_sha256)


def m_stale_relations(ds, t, s, tmp):
    return (s.with_objects(s.objects, relations=()), t, None) if s.relations else None


MUTATIONS: tuple[Mutation, ...] = (
    Mutation("wrong_answer", "reference answer is wrong", ("answer_mismatch",), m_wrong_answer),
    Mutation("answer_type_swap", "answer type does not fit the capability", ("schema_invalid",), m_type_swap),
    Mutation("drop_evidence", "evidence trace is missing an object", ("evidence_mismatch",), m_drop_evidence),
    Mutation("ghost_evidence", "evidence trace names an object that does not exist", ("schema_invalid",), m_ghost_evidence),
    Mutation("leak_object_id", "question leaks an internal object id", ("leakage",), m_leak_id),
    Mutation("leak_coordinates", "question leaks a pixel coordinate", ("leakage",), m_leak_coordinates),
    Mutation("bad_difficulty", "difficulty outside 1..4", ("schema_invalid",), m_bad_difficulty),
    Mutation("occlude_evidence", "an object hides evidence in front of the camera", ("evidence_not_visible", "label_not_visible", "evidence_mismatch"), m_occlude_evidence),
    Mutation("straddle_zone_border", "worker half in, half out of the zone", ("ambiguous_straddle",), m_straddle),
    Mutation("boundary_nudge", "worker's feet 3 px inside the zone border", ("low_margin",), m_boundary_nudge),
    Mutation("duplicate_label", "two workers share the label the question uses", ("label_not_unique",), m_duplicate_label),
    Mutation("tampered_image", "one pixel of the stored image changed", ("render_hash_mismatch",), m_tamper_image),
    Mutation("stale_relations", "stored relations no longer match the scene", ("relations_stale",), m_stale_relations),
)


def run_mutation_testing(ds: Dataset, per_kind: int = 20) -> dict[str, Any]:
    margin = int(ds.manifest["config"]["margin_px"])
    tmp = Path(tempfile.mkdtemp(prefix="safesight_mut_"))
    # controls: honest tasks must still be accepted (no false rejections)
    false_rejects = [t.task_id for t in ds.tasks
                     if not val.validate_task(ds.scene(t.scene_id), t, ds.artifact(t.scene_id), margin=margin).valid]
    per: dict[str, dict[str, Any]] = {}
    survivors: list[dict[str, Any]] = []
    for m in MUTATIONS:
        applied = killed = 0
        codes: Counter[str] = Counter()
        for t in ds.tasks:
            if applied >= per_kind:
                break
            scene = ds.scene(t.scene_id)
            case = m.build(ds, t, scene, tmp)
            if case is None:
                continue
            s2, t2, art2 = case
            res = val.validate_task(s2, t2, art2, margin=margin)
            applied += 1
            codes.update(res.errors)
            if not res.valid and set(res.errors) & set(m.expect):
                killed += 1
            else:
                survivors.append({"mutation": m.name, "task": t.task_id, "errors": list(res.errors), "valid": res.valid})
        per[m.name] = {"description": m.description, "expected": list(m.expect), "applied": applied, "killed": killed,
                       "codes": dict(sorted(codes.items()))}
    applied_total = sum(p["applied"] for p in per.values())
    killed_total = sum(p["killed"] for p in per.values())
    return {"controls": {"tested": len(ds.tasks), "false_rejects": false_rejects},
            "mutations": per, "applied": applied_total, "killed": killed_total,
            "kill_rate": (killed_total / applied_total) if applied_total else None, "survivors": survivors}


def mutation_markdown(result: dict[str, Any]) -> str:
    rows = "\n".join(f"| `{n}` | {p['description']} | {p['applied']} | {p['killed']} | {', '.join(p['expected'])} |"
                     for n, p in result["mutations"].items())
    c = result["controls"]
    rate = "n/a" if result["kill_rate"] is None else f"{100 * result['kill_rate']:.0f}%"
    surv = "none" if not result["survivors"] else json.dumps(result["survivors"][:5])
    return f"""# Validator mutation testing

Deliberate defects are injected into accepted tasks; the validator must reject each one for the expected reason.

- Controls: {c['tested'] - len(c['false_rejects'])}/{c['tested']} honest tasks accepted (false rejections: {len(c['false_rejects'])})
- Mutants: {result['killed']}/{result['applied']} killed (**kill rate {rate}**)
- Surviving mutants: {surv}

| mutation | injected defect | applied | killed | expected rejection |
|---|---|---|---|---|
{rows}
"""


def write_mutation_report(ds: Dataset, result: dict[str, Any]) -> Path:
    out = ds.root / "validation"
    out.mkdir(exist_ok=True)
    (out / "mutation_testing.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    md = out / "MUTATION_TESTING.md"
    md.write_text(mutation_markdown(result), encoding="utf-8")
    return md
