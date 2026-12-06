"""Fail-closed validation. An uncertain task is rejected, never silently accepted.

Per task the validator proves three separate things (see the architecture doc):
  1. image sufficiency  - evidence is visible (pixel-exact, from the segmentation id-map);
  2. question validity  - exactly one answer, stable under +/- ``margin`` px of geometric noise,
                          no leaked internals, referenced labels exist exactly once;
  3. pipeline integrity - re-derived answer == stored answer, re-rendered image == stored hash.
"""
from __future__ import annotations

import re
from typing import Any

from PIL import Image

from . import evidence as ev
from . import geometry as geo
from . import renderer, rules
from .domain import (ANSWER_TYPES, CAPABILITIES, DEFAULT_MARGIN, LABELS, SceneSpec, TaskSpec,
                     ValidationResult, sha256_hex)
from .rules import VIOLATION_CODES, RuleError

CHECK_NAMES = ("schema", "evidence", "visibility", "solvability", "robustness", "ambiguity", "leakage", "integrity")
_ERROR_CATEGORY = {
    "schema_invalid": "schema", "evidence_mismatch": "evidence", "evidence_missing": "evidence",
    "evidence_not_visible": "visibility", "label_not_visible": "visibility",
    "answer_mismatch": "solvability", "rule_error": "solvability", "low_margin": "robustness",
    "ambiguous_straddle": "ambiguity", "label_not_unique": "ambiguity", "exits_missing": "ambiguity",
    "leakage": "leakage", "render_hash_mismatch": "integrity", "relations_stale": "integrity",
}
_LEAK_WORDS = re.compile(r"\b(bbox|bounding|coordinate|scene[_ ]?id|object[_ ]?id|reference answer|ground truth|evidence)\b", re.I)
_INTEGRITY_CACHE: dict[tuple[str, str], bool] = {}


def _expected_answer_type(task: TaskSpec) -> str:
    cap, p = task.capability, task.params
    if cap == "count_visible":
        return "integer"
    if cap == "comparison":
        return "label"
    if cap == "hazard_rule":
        return "json"
    if cap == "reachability" and p.get("mode") == "label":
        return "label"
    return "boolean"


def _answer_well_formed(answer: Any, answer_type: str) -> bool:
    if answer_type == "integer":
        return isinstance(answer, int) and not isinstance(answer, bool) and answer >= 0
    if answer_type == "boolean":
        return isinstance(answer, bool)
    if answer_type == "label":
        return answer in LABELS
    if answer_type == "json":
        return (isinstance(answer, dict) and set(answer) == {"unsafe", "violations"}
                and isinstance(answer["unsafe"], bool) and isinstance(answer["violations"], list)
                and all(v in VIOLATION_CODES for v in answer["violations"])
                and answer["violations"] == sorted(set(answer["violations"]))
                and answer["unsafe"] == bool(answer["violations"]))
    return False


def _schema_errors(scene: SceneSpec, task: TaskSpec) -> list[str]:
    out: list[str] = []
    ids = [o.object_id for o in scene.objects]
    if len(ids) != len(set(ids)):
        out.append("duplicate object ids")
    for o in scene.objects:
        b = o.bbox
        if b.x < 0 or b.y < 0 or b.x2 > scene.width or b.y2 > scene.height:
            out.append(f"{o.object_id} outside canvas")
    if task.scene_id != scene.scene_id:
        out.append("task.scene_id does not match scene")
    if task.capability not in CAPABILITIES or task.answer_type not in ANSWER_TYPES:
        out.append("unknown capability or answer type")
    elif task.answer_type != _expected_answer_type(task):
        out.append(f"answer_type {task.answer_type} does not fit capability {task.capability}")
    elif not _answer_well_formed(task.reference_answer, task.answer_type):
        out.append(f"reference answer {task.reference_answer!r} is not a valid {task.answer_type}")
    if not 1 <= task.difficulty <= 4:
        out.append("difficulty outside 1..4")
    for oid in task.evidence_object_ids:
        if oid not in ids:
            out.append(f"evidence id {oid} not in scene")
    return out


def _referenced_labels(task: TaskSpec) -> list[tuple[str, str]]:
    refs = []
    for key, kind in (("worker", "worker"), ("pallet", "pallet"), ("remove", "pallet"), ("exit", "exit")):
        if key in task.params:
            refs.append((kind, str(task.params[key])))
    return refs


def _straddle_errors(scene: SceneSpec, task: TaskSpec) -> list[str]:
    return straddle_errors(scene, task.capability, task.params)


def straddle_errors(scene: SceneSpec, cap: str, p: dict[str, Any]) -> list[str]:
    """A body that is partly in and partly out of the zone has no clean answer: reject it."""
    zone = rules.rect_of(rules.zone_object(scene))
    workers: list = []
    forklifts: list = []
    if cap == "relation" and p.get("subtype") == "worker_in_zone":
        workers = [rules.worker_object(scene, str(p["worker"]))]
    elif cap == "relation" and p.get("subtype") == "any_forklift_in_zone":
        forklifts = scene.of_kind("forklift")
    elif cap == "hazard_rule" or (cap == "counterfactual" and p.get("variant") == "ppe"):
        workers, forklifts = scene.of_kind("worker"), scene.of_kind("forklift")
    out = []
    for o in workers + forklifts:
        r = rules.rect_of(o)
        if geo.intersects(r, zone) and not geo.contains_rect(zone, r):
            out.append(f"{o.object_id} straddles the zone border")
    return out


def _leak_errors(scene: SceneSpec, task: TaskSpec) -> list[str]:
    q = task.question
    out = [f"object id {o.object_id!r} appears in the question" for o in scene.objects if o.object_id in q]
    if re.search(r"\b\d{3,}\b", q):
        out.append("question contains a coordinate-like number")
    if _LEAK_WORDS.search(q):
        out.append("question mentions hidden-structure vocabulary")
    return out


def _integrity_errors(scene: SceneSpec, image: renderer.RenderArtifact | None) -> list[str]:
    out: list[str] = []
    if tuple(rules.compute_relations(scene)) != tuple(scene.relations):
        out.append("stored relations differ from derived relations")
    if image is not None:
        stat = image.png_path.stat() if image.png_path.exists() else None
        key = (scene.content_hash(), image.png_sha256, str(image.png_path),
               (stat.st_mtime_ns, stat.st_size) if stat else None)           # a changed file must never hit a stale cache
        if key not in _INTEGRITY_CACHE:
            ok = True
            try:
                fresh = renderer.render_image(scene)
                if image.renderer_version == renderer.renderer_signature():    # hashes are only comparable per Pillow build
                    ok = sha256_hex(renderer.render_png_bytes(scene)) == image.png_sha256
                if ok and stat:
                    with Image.open(image.png_path) as on_disk:
                        ok = on_disk.convert("RGB").tobytes() == fresh.convert("RGB").tobytes()
            except Exception:                                                   # unreadable / corrupt image
                ok = False
            _INTEGRITY_CACHE[key] = ok
        if not _INTEGRITY_CACHE[key]:
            out.append("re-rendered image does not match stored hash")
    return out


def scene_integrity_errors(scene: SceneSpec, image: renderer.RenderArtifact | None) -> list[str]:
    """Scene-level integrity: stored relations are current and the image re-renders identically."""
    return _integrity_errors(scene, image)


def validate_task(scene: SceneSpec, task: TaskSpec, image: renderer.RenderArtifact | None = None, *,
                  vis: dict[str, dict[str, float]] | None = None, margin: int | None = None) -> ValidationResult:
    margin = int(margin if margin is not None else scene.metadata.get("margin_px", DEFAULT_MARGIN))
    codes: list[str] = []
    details: list[str] = []

    def fail(code: str, detail: str) -> None:
        codes.append(code)
        details.append(f"{code}: {detail}")

    for e in _schema_errors(scene, task):
        fail("schema_invalid", e)

    if not codes:                                   # later checks assume a well-formed task
        try:
            spec = ev.evidence_spec(scene, task.capability, task.params)
        except (RuleError, KeyError) as exc:
            spec = {}
            fail("schema_invalid", f"cannot build evidence: {exc}")

        if not codes:
            if tuple(ev.evidence_ids(spec)) != tuple(sorted(task.evidence_object_ids)):
                fail("evidence_mismatch", f"stored {sorted(task.evidence_object_ids)} != derived {sorted(spec)}")
            if not spec and not (task.capability == "count_visible" and task.reference_answer == 0):
                fail("evidence_missing", "task has no evidence objects")

            vis = vis if vis is not None else renderer.visibility(scene)
            for e in ev.check_visibility(spec, vis, scene):
                fail("label_not_visible" if e.startswith("label_not_visible") else "evidence_not_visible", e)

            for kind, label in _referenced_labels(task):
                if sum(1 for o in scene.of_kind(kind) if o.label == label) != 1:
                    fail("label_not_unique", f"{kind} label {label!r} must appear exactly once")
            if task.capability == "comparison" or (task.capability == "reachability" and task.params.get("mode") == "label"):
                if rules.exit_labels(scene) != ["A", "B"]:
                    fail("exits_missing", "comparison needs exits A and B")

            try:
                for e in _straddle_errors(scene, task):
                    fail("ambiguous_straddle", e)
            except RuleError as exc:
                fail("rule_error", str(exc))

            try:
                base = rules.derive_answer(scene, task.capability, task.params, vis=vis, tol=0)
                if base != task.reference_answer:
                    fail("answer_mismatch", f"re-derived {base!r} != stored {task.reference_answer!r}")
                for tol in (-margin, margin):
                    alt = rules.derive_answer(scene, task.capability, task.params, vis=vis, tol=tol)
                    if alt != task.reference_answer:
                        fail("low_margin", f"answer {alt!r} at tol={tol:+d}px differs from {task.reference_answer!r}")
            except (RuleError, KeyError) as exc:
                fail("rule_error", str(exc))

            for e in _leak_errors(scene, task):
                fail("leakage", e)

    for e in _integrity_errors(scene, image):
        fail("render_hash_mismatch" if "hash" in e else "relations_stale", e)

    unique_codes = tuple(dict.fromkeys(codes))
    checks = {name: not any(_ERROR_CATEGORY[c] == name for c in unique_codes) for name in CHECK_NAMES}
    return ValidationResult(task.task_id, not unique_codes, checks, unique_codes, tuple(details))


# --------------------------------------------------------------------------- #
# Dataset-level checks: duplicates and near-duplicates
# --------------------------------------------------------------------------- #
def _signature(scene: SceneSpec, cell: int = 48) -> frozenset[tuple[str, int, int]]:
    return frozenset((o.kind, o.bbox.x // cell, o.bbox.y // cell) for o in scene.objects)


def validate_dataset(tasks: list[TaskSpec], scenes: dict[str, SceneSpec], *,
                     near_dup_threshold: float = 0.92) -> dict[str, Any]:
    issues: dict[str, list[Any]] = {"duplicate_task_ids": [], "duplicate_task_content": [],
                                    "duplicate_question_per_scene": [], "near_duplicate_scenes": []}
    seen_ids: set[str] = set()
    seen_content: set[str] = set()
    seen_q: set[tuple[str, str]] = set()
    for t in tasks:
        if t.task_id in seen_ids:
            issues["duplicate_task_ids"].append(t.task_id)
        seen_ids.add(t.task_id)
        content = sha256_hex(f"{t.scene_id}|{t.capability}|{sorted(t.params.items())}")
        if content in seen_content:
            issues["duplicate_task_content"].append(t.task_id)
        seen_content.add(content)
        if (t.scene_id, t.question) in seen_q:
            issues["duplicate_question_per_scene"].append(t.task_id)
        seen_q.add((t.scene_id, t.question))
    ids = sorted({t.scene_id for t in tasks if t.scene_id in scenes})
    sigs = {sid: _signature(scenes[sid]) for sid in ids}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            sa, sb = scenes[a], scenes[b]
            related = (sa.metadata.get("parent") in (b, None) and sa.metadata.get("parent") == b) or \
                      (sb.metadata.get("parent") == a) or \
                      (sa.metadata.get("parent") is not None and sa.metadata.get("parent") == sb.metadata.get("parent"))
            if related:
                continue
            union = len(sigs[a] | sigs[b]) or 1
            if len(sigs[a] & sigs[b]) / union >= near_dup_threshold:
                issues["near_duplicate_scenes"].append([a, b])
    return {"ok": not any(issues.values()), "issues": issues, "tasks": len(tasks), "scenes": len(ids)}
