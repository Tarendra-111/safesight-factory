"""Dataset construction and storage.

Layout of an output directory::

    manifest.json  index.json  config.json
    images/<scene_id>.png|.svg          # canonical renders
    scenes/<scene_id>.json              # scene graph + derived facts (HIDDEN from models)
    public/<task_id>/public_task.json   # all a model ever sees: question + image (adapters are pointed here)
    bundles/<task_id>/public_task.json  # self-contained bundle: public payload plus the hidden files below
                      ground_truth.json # reference answer, evidence ids (HIDDEN)
                      scene.json  image.png  validation.json
    validation/validation.json  mutation_report.json  VALIDATION_REPORT.md

Prompt isolation is structural: ``build_model_prompt`` reads *only* ``public_task.json``.
"""
from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from . import renderer, rules
from . import task_factory as tf
from . import validator as val
from .config import PipelineConfig
from .domain import (PROMPT_VERSION, RULE_SET_VERSION, SceneSpec, TaskSpec, ValidationResult,
                     canonical_json, derive_seed, sha256_hex)
from .scene_factory import (MUTATIONS, MutationNotApplicable, SceneGenerationError, generate_scene,
                            mutate_scene)

PROMPT_PREAMBLE = ("You are analysing a synthetic top-down image of a warehouse. Look carefully, "
                   "then answer in exactly the format the question requests.\n\n")
UNIT_ATTEMPTS = 30


class BuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class PublicTask:
    """The only fields a model-facing component may touch."""
    task_id: str
    question: str
    image_path: Path


def public_dict(task: TaskSpec) -> dict[str, Any]:
    return {"task_id": task.task_id, "question": task.question, "image": "image.png",
            "prompt_version": PROMPT_VERSION}


def _dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def write_task_bundle(task: TaskSpec, scene: SceneSpec, image: renderer.RenderArtifact, destination: Path,
                      validation: ValidationResult | None = None, facts: dict[str, Any] | None = None) -> Path:
    bundle = Path(destination) / task.task_id
    bundle.mkdir(parents=True, exist_ok=True)
    _dump(bundle / "public_task.json", public_dict(task))
    _dump(bundle / "ground_truth.json", task.to_dict())
    _dump(bundle / "scene.json", {"scene": scene.to_dict(), "facts": facts or {}})
    shutil.copyfile(image.png_path, bundle / "image.png")
    if validation is not None:
        _dump(bundle / "validation.json", validation.to_dict())
    # Public mirror: the only directory an adapter is ever pointed at. It holds the question
    # and the image and nothing else, so no model-facing code can stumble on a hidden file.
    public = Path(destination).parent / "public" / task.task_id
    public.mkdir(parents=True, exist_ok=True)
    _dump(public / "public_task.json", public_dict(task))
    shutil.copyfile(image.png_path, public / "image.png")
    return bundle


def build_model_prompt(bundle_path: Path) -> tuple[Path, str]:
    """Return (image path, prompt) built from the public payload only."""
    bundle_path = Path(bundle_path)
    public = json.loads((bundle_path / "public_task.json").read_text(encoding="utf-8"))
    return bundle_path / public["image"], PROMPT_PREAMBLE + public["question"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
class Dataset:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest: dict[str, Any] = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        self.tasks: list[TaskSpec] = [
            TaskSpec.from_dict(json.loads((self.bundle(e["task_id"]) / "ground_truth.json").read_text(encoding="utf-8")))
            for e in index]
        self.by_id = {t.task_id: t for t in self.tasks}
        self._scenes: dict[str, SceneSpec] = {}

    @classmethod
    def load(cls, root: Path | str) -> "Dataset":
        return cls(Path(root))

    def bundle(self, task_id: str) -> Path:
        return self.root / "bundles" / task_id

    def public_dir(self, task_id: str) -> Path:
        return self.root / "public" / task_id

    def scene(self, scene_id: str) -> SceneSpec:
        if scene_id not in self._scenes:
            data = json.loads((self.root / "scenes" / f"{scene_id}.json").read_text(encoding="utf-8"))
            self._scenes[scene_id] = SceneSpec.from_dict(data["scene"])
        return self._scenes[scene_id]

    def scene_record(self, scene_id: str) -> dict[str, Any]:
        return json.loads((self.root / "scenes" / f"{scene_id}.json").read_text(encoding="utf-8"))

    def image_path(self, scene_id: str) -> Path:
        return self.root / "images" / f"{scene_id}.png"

    def artifact(self, scene_id: str) -> renderer.RenderArtifact:
        img = self.scene_record(scene_id)["image"]
        svg = self.root / "images" / f"{scene_id}.svg"
        return renderer.RenderArtifact(svg, self.image_path(scene_id), svg, img["renderer"], img["svg_sha256"], img["png_sha256"])

    def public_tasks(self) -> list[PublicTask]:
        out = []
        for t in self.tasks:
            pub = json.loads((self.public_dir(t.task_id) / "public_task.json").read_text(encoding="utf-8"))
            out.append(PublicTask(t.task_id, pub["question"], self.public_dir(t.task_id) / pub["image"]))
        return out

    def validation(self) -> dict[str, Any]:
        return json.loads((self.root / "validation" / "validation.json").read_text(encoding="utf-8"))

    def mutation_report(self) -> dict[str, Any]:
        return json.loads((self.root / "validation" / "mutation_report.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #
@dataclass
class BuildResult:
    root: Path
    manifest: dict[str, Any]
    tasks: list[TaskSpec]
    answer_hashes: dict[str, str]


class _State:
    def __init__(self, root: Path, config: PipelineConfig):
        self.root, self.config = root, config
        self.tasks: list[TaskSpec] = []
        self.scenes: dict[str, SceneSpec] = {}
        self.arts: dict[str, renderer.RenderArtifact] = {}
        self.validations: dict[str, ValidationResult] = {}
        self.balancer = tf.Balancer()
        self.rejections: Counter[str] = Counter()
        self.units: Counter[str] = Counter()
        self.pairs: list[dict[str, Any]] = []
        self.pair_tasks = 0
        self.controls = 0
        self.pair_count = 0

    # -- persistence ------------------------------------------------------ #
    def ensure_scene(self, scene: SceneSpec) -> renderer.RenderArtifact:
        if scene.scene_id in self.arts:
            return self.arts[scene.scene_id]
        art = renderer.render_scene(scene, self.root / "images" / f"{scene.scene_id}.svg")
        facts = rules.derive_facts(scene)
        _dump(self.root / "scenes" / f"{scene.scene_id}.json", {
            "scene": scene.to_dict(), "facts": facts, "visibility": renderer.visibility(scene),
            "image": {"png_sha256": art.png_sha256, "svg_sha256": art.sha256, "renderer": art.renderer_version}})
        self.scenes[scene.scene_id] = scene
        self.arts[scene.scene_id] = art
        return art

    def commit(self, scene: SceneSpec, tasks: list[TaskSpec], results: dict[str, ValidationResult]) -> None:
        art = self.ensure_scene(scene)
        facts = rules.derive_facts(scene)
        for t in tasks:
            write_task_bundle(t, scene, art, self.root / "bundles", results[t.task_id], facts)
            self.tasks.append(t)
            self.validations[t.task_id] = results[t.task_id]
            self.balancer.record(t.capability, t.params, t.reference_answer)

    def discard_scene_files(self, scene: SceneSpec) -> None:
        for suffix in (".png", ".svg"):
            (self.root / "images" / f"{scene.scene_id}{suffix}").unlink(missing_ok=True)
        (self.root / "scenes" / f"{scene.scene_id}.json").unlink(missing_ok=True)
        self.scenes.pop(scene.scene_id, None)
        self.arts.pop(scene.scene_id, None)


def _reset(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in ("bundles", "public", "images", "scenes", "validation", "results"):
        shutil.rmtree(root / name, ignore_errors=True)
    for name in ("manifest.json", "index.json", "config.json"):
        (root / name).unlink(missing_ok=True)


def _scene_for(config: PipelineConfig, unit_no: int, attempt: int, difficulty: int) -> SceneSpec | None:
    seed = derive_seed(config.seed, "unit", unit_no, attempt)
    try:
        return generate_scene(seed, difficulty, "warehouse_safety", margin=config.margin_px)
    except SceneGenerationError:
        return None


def _validate_all(scene: SceneSpec, tasks: list[TaskSpec], vis, margin: int, st: _State) -> dict[str, ValidationResult]:
    out: dict[str, ValidationResult] = {}
    for t in tasks:
        r = val.validate_task(scene, t, vis=vis, margin=margin)
        out[t.task_id] = r
        if not r.valid:
            for code in r.errors:
                st.rejections[f"{t.capability}:{code}"] += 1
    return out


def _try_ladder_or_basic(st: _State, unit: str, unit_no: int, remaining: int) -> bool:
    cfg = st.config
    difficulty = cfg.difficulties[unit_no % len(cfg.difficulties)]
    want_unsafe = None
    need_bad_ppe = False
    if unit == "hazard_rule":
        c = st.balancer.counts.get(("hazard_rule", ""), {})
        want_unsafe = c.get("unsafe=True", 0) <= c.get("unsafe=False", 0)
    elif unit == "basic" and "attribute" in cfg.basic:
        c = st.balancer.counts.get(("attribute", ""), {})
        need_bad_ppe = c.get("True", 0) > c.get("False", 0)       # steer toward a non-compliant worker
    for attempt in range(UNIT_ATTEMPTS):
        scene = _scene_for(cfg, unit_no, attempt, difficulty)
        if scene is None:
            st.rejections["scene_generation_failed"] += 1
            continue
        steering = attempt < UNIT_ATTEMPTS - 6
        if want_unsafe is not None and steering and bool(rules.violations(scene)) != want_unsafe:
            continue
        if need_bad_ppe and steering and all(rules.ppe_complete(w) for w in scene.of_kind("worker")):
            continue
        vis = renderer.visibility(scene)
        seed = derive_seed(cfg.seed, "task", unit_no, attempt)
        if unit == "basic":
            tasks = tf.build_basic_unit(scene, cfg.basic, seed, vis=vis, split=cfg.split, balancer=st.balancer,
                                        limit=min(4, remaining))
        else:
            tasks = tf.build_ladder(scene, unit, seed, vis=vis, split=cfg.split, max_probes=cfg.max_probes,
                                    balancer=st.balancer)
        if not tasks:
            st.rejections[f"{unit}:no_candidate"] += 1
            continue
        results = _validate_all(scene, tasks, vis, cfg.margin_px, st)
        if unit != "basic":
            if not results[tasks[0].task_id].valid:                 # composite rejected: drop the unit
                continue
        kept = [t for t in tasks if results[t.task_id].valid][:remaining]
        if not kept:
            continue
        if unit != "basic":
            ids = {t.task_id for t in kept}
            kept = [replace(kept[0], probe_ids=tuple(p for p in kept[0].probe_ids if p in ids))] + kept[1:]
            results[kept[0].task_id] = results[kept[0].task_id]
        art = st.ensure_scene(scene)
        problems = val.scene_integrity_errors(scene, art)
        if problems:
            st.rejections["integrity"] += 1
            st.discard_scene_files(scene)
            continue
        st.commit(scene, kept, results)
        st.units[unit] += 1
        return True
    st.units[f"{unit}:exhausted"] += 1
    return False


def _try_pair(st: _State, cap: str, unit_no: int) -> bool:
    cfg = st.config
    difficulty = cfg.difficulties[unit_no % len(cfg.difficulties)]
    control = st.controls < cfg.control_share * (st.pair_count + 1)
    want_unsafe = None
    if cap == "hazard_rule":
        c = st.balancer.counts.get(("hazard_rule", ""), {})
        want_unsafe = c.get("unsafe=True", 0) <= c.get("unsafe=False", 0)
    for attempt in range(UNIT_ATTEMPTS):
        scene = _scene_for(cfg, unit_no, attempt, difficulty)
        if scene is None:
            continue
        if want_unsafe is not None and attempt < UNIT_ATTEMPTS - 6 and bool(rules.violations(scene)) != want_unsafe:
            continue
        vis = renderer.visibility(scene)
        import random
        rng = random.Random(derive_seed(cfg.seed, "pair", unit_no, attempt))
        for plan in tf.pair_plans(scene, cap, rng, control, vis)[:10]:
            try:
                variant = mutate_scene(scene, plan.mutation, target=plan.target, margin=cfg.margin_px)
            except MutationNotApplicable:
                continue
            if variant.scene_id == scene.scene_id:
                continue
            vvis = renderer.visibility(variant)
            gid = "cf-" + sha256_hex(f"{scene.scene_id}|{plan.mutation}|{canonical_json(plan.params)}")[:10]
            seed = derive_seed(cfg.seed, "task", unit_no, attempt)
            try:
                base_t = tf.build_task(scene, cap, seed, params=plan.params, vis=vis, split=cfg.split,
                                       pair_role="base", group=gid)
                var_t = tf.build_task(variant, cap, seed, params=plan.params, vis=vvis, split=cfg.split,
                                      pair_role="flip", group=gid, template_id=base_t.template_id)
            except (rules.RuleError, tf.TaskNotApplicable):
                continue
            flipped = base_t.reference_answer != var_t.reference_answer
            if plan.expect == "control" and flipped:
                continue
            if plan.expect == "flip" and not flipped and cap != "hazard_rule":
                continue
            var_t = replace(var_t, pair_role="flip" if flipped else "control")
            rb = val.validate_task(scene, base_t, vis=vis, margin=cfg.margin_px)
            rv = val.validate_task(variant, var_t, vis=vvis, margin=cfg.margin_px)
            if not (rb.valid and rv.valid):
                for r in (rb, rv):
                    for code in r.errors:
                        st.rejections[f"pair:{cap}:{code}"] += 1
                continue
            fa, fb = rules.derive_facts(scene), rules.derive_facts(variant)
            diff = rules.facts_diff(fa, fb)
            if not tf.locality_ok(plan.mutation, plan.target, diff):
                st.rejections["pair:locality"] += 1
                continue
            ba, va = st.ensure_scene(scene), st.ensure_scene(variant)
            if val.scene_integrity_errors(scene, ba) or val.scene_integrity_errors(variant, va):
                st.rejections["integrity"] += 1
                st.discard_scene_files(variant)
                continue
            st.commit(scene, [base_t], {base_t.task_id: rb})
            st.commit(variant, [var_t], {var_t.task_id: rv})
            st.pair_count += 1
            st.pair_tasks += 2
            st.controls += int(not flipped)
            st.units["pair"] += 1
            st.pairs.append({
                "group": gid, "capability": cap, "mutation": plan.mutation, "target": plan.target,
                "base_scene": scene.scene_id, "variant_scene": variant.scene_id,
                "base_task": base_t.task_id, "variant_task": var_t.task_id,
                "expected": "flip" if flipped else "control", "intended": plan.expect,
                "base_answer": base_t.reference_answer, "variant_answer": var_t.reference_answer,
                "flipped": flipped, "facts_changed": diff, "locality_ok": True,
                "mutation_info": variant.metadata.get("mutation_info", {}),
            })
            return True
    st.units["pair:exhausted"] += 1
    return False


def mutation_sweep(scenes: list[SceneSpec], limit: int = 12, margin: int = 8) -> dict[str, Any]:
    """Apply every mutation to a sample of scenes; verify each only changes the facts it may."""
    stats = {m: {"applied": 0, "locality_ok": 0, "answer_flips": 0, "not_applicable": 0} for m in MUTATIONS}
    violations: list[dict[str, Any]] = []
    for scene in scenes[:limit]:
        base_facts = rules.derive_facts(scene)
        for m in MUTATIONS:
            try:
                variant = mutate_scene(scene, m, margin=margin)
            except MutationNotApplicable:
                stats[m]["not_applicable"] += 1
                continue
            stats[m]["applied"] += 1
            diff = rules.facts_diff(base_facts, rules.derive_facts(variant))
            target = variant.metadata.get("mutation_info", {}).get("target")
            ok = tf.locality_ok(m, target, diff)
            stats[m]["locality_ok"] += int(ok)
            stats[m]["answer_flips"] += int(bool(diff))
            if not ok:
                violations.append({"scene": scene.scene_id, "mutation": m, "diff": diff})
    total = sum(s["applied"] for s in stats.values())
    ok_total = sum(s["locality_ok"] for s in stats.values())
    return {"per_mutation": stats, "applied": total, "locality_ok": ok_total, "violations": violations}


def variation_summary(scenes: list[SceneSpec], tasks: list[TaskSpec]) -> dict[str, Any]:
    n_objects = [len(s.objects) for s in scenes]
    ppe_combos = Counter((bool(o.attributes.get("helmet")), bool(o.attributes.get("vest")))
                         for s in scenes for o in s.of_kind("worker"))
    viol_sets = Counter(",".join(rules.violations(s)) or "SAFE" for s in scenes)
    return {
        "object_count": {"min": min(n_objects), "max": max(n_objects), "distinct": len(set(n_objects))},
        "ppe_attribute_combinations": {f"helmet={h},vest={v}": n for (h, v), n in sorted(ppe_combos.items())},
        "scenes_with_occlusion": sum(1 for s in scenes if s.metadata.get("occlusion")),
        "scenes_with_distractors": sum(1 for s in scenes if s.of_kind("sign") or s.of_kind("cart")),
        "scenes_with_decoy_exit_sign": sum(1 for s in scenes if any(o.attributes.get("text") == "EXIT" for o in s.of_kind("sign"))),
        "scenes_with_near_miss_pallet": sum(1 for s in scenes if any("near_miss" in o.attributes for o in s.of_kind("pallet"))),
        "scenes_with_pen_or_barrier": sum(1 for s in scenes if s.metadata.get("structures")),
        "rule_outcomes": dict(sorted(viol_sets.items())),
        "forklift_headings": dict(sorted(Counter(o.attributes.get("heading") for s in scenes for o in s.of_kind("forklift")).items())),
        "capabilities": dict(sorted(Counter(t.capability for t in tasks).items())),
        "independent_dimensions": 7,
    }


def _distribution(tasks: list[TaskSpec]) -> dict[str, Any]:
    ans: dict[str, Counter[str]] = {}
    for t in tasks:
        g = "/".join(x for x in tf.Balancer.group(t.capability, t.params) if x)
        ans.setdefault(g, Counter())[tf.Balancer.key(t.reference_answer)] += 1
    return {
        "capability": dict(sorted(Counter(t.capability for t in tasks).items())),
        "difficulty": dict(sorted(Counter(t.difficulty for t in tasks).items())),
        "layer": dict(sorted(Counter(t.layer for t in tasks).items())),
        "role": dict(sorted(Counter(t.role for t in tasks).items())),
        "hops": dict(sorted(Counter(t.hops for t in tasks).items())),
        "answer_type": dict(sorted(Counter(t.answer_type for t in tasks).items())),
        "template": dict(sorted(Counter(t.template_id for t in tasks).items())),
        "pair_role": dict(sorted(Counter(str(t.pair_role) for t in tasks).items())),
        "answers_by_group": {g: dict(sorted(c.items())) for g, c in sorted(ans.items())},
    }


def build_dataset(config: PipelineConfig, output_dir: Path | str | None = None,
                  progress: Callable[[str], None] | None = None) -> BuildResult:
    root = Path(output_dir if output_dir is not None else config.output_dir)
    _reset(root)
    t0 = time.time()
    st = _State(root, config)
    pair_caps = [c for c in ("relation", "attribute", "comparison", "hazard_rule", "reachability") if c in config.capabilities]
    cycle: list[str] = list(config.composite) + (["basic"] if config.basic else [])
    if not cycle:
        raise BuildError("config enables no capabilities")
    cycle_i = pair_i = unit_no = failures = 0
    while len(st.tasks) < config.task_count:
        remaining = config.task_count - len(st.tasks)
        want_pair = bool(pair_caps) and remaining >= 2 and st.pair_tasks < config.pair_share * (len(st.tasks) + 2)
        if want_pair:
            ok = _try_pair(st, pair_caps[pair_i % len(pair_caps)], unit_no)
            pair_i += 1
        else:
            unit = cycle[cycle_i % len(cycle)]
            cycle_i += 1
            ok = _try_ladder_or_basic(st, unit, unit_no, remaining)
        unit_no += 1
        failures = 0 if ok else failures + 1
        if failures > 40:
            raise BuildError(f"cannot build more tasks (have {len(st.tasks)} of {config.task_count}); "
                             f"rejections: {dict(st.rejections)}")
        if progress and ok:
            progress(f"{len(st.tasks)}/{config.task_count} tasks")

    tasks = st.tasks
    ds_report = val.validate_dataset(tasks, st.scenes)
    sweep = mutation_sweep([s for s in st.scenes.values() if not s.metadata.get("mutation")],
                           margin=config.margin_px)
    scene_list = sorted(st.scenes.values(), key=lambda s: s.scene_id)
    answer_hashes = {t.task_id: t.answer_hash() for t in tasks}
    manifest: dict[str, Any] = {
        "name": "SafeSight Factory", "version": "1.0.0", "config": config.to_dict(),
        "versions": {"rule_set": RULE_SET_VERSION, "prompt": PROMPT_VERSION, "renderer": renderer.renderer_signature()},
        "counts": {"tasks": len(tasks), "scenes": len(st.scenes), "pairs": st.pair_count,
                   "flip_pairs": sum(1 for p in st.pairs if p["flipped"]),
                   "control_pairs": sum(1 for p in st.pairs if not p["flipped"])},
        "distribution": _distribution(tasks),
        "variation": variation_summary(scene_list, tasks),
        "reproducibility": {
            "task_ids_hash": sha256_hex("\n".join(sorted(answer_hashes))),
            "answer_hash": sha256_hex("\n".join(f"{k}:{v}" for k, v in sorted(answer_hashes.items()))),
            "scene_hash": sha256_hex("\n".join(s.content_hash() for s in scene_list)),
        },
        "image_hashes": {sid: a.png_sha256 for sid, a in sorted(st.arts.items())},
        "validation": {
            "tasks_accepted": len(tasks), "all_checks_passed": all(v.valid for v in st.validations.values()),
            "rejected_by_code": dict(sorted(st.rejections.items())),
            "dataset_checks": ds_report["ok"], "mutation_locality": f"{sweep['locality_ok']}/{sweep['applied']}",
            "units": dict(sorted(st.units.items())),
        },
        "build_seconds": round(time.time() - t0, 2),
    }
    manifest = json.loads(json.dumps(manifest))            # identical in memory and on disk (string keys)
    index = [{"task_id": t.task_id, "scene_id": t.scene_id, "capability": t.capability, "role": t.role,
              "pair_role": t.pair_role, "group": t.counterfactual_group, "difficulty": t.difficulty,
              "layer": t.layer, "hops": t.hops, "template_id": t.template_id, "answer_type": t.answer_type,
              "probe_ids": list(t.probe_ids)} for t in tasks]
    _dump(root / "manifest.json", manifest)
    _dump(root / "index.json", index)
    _dump(root / "config.json", config.to_dict())
    _dump(root / "validation" / "validation.json", {
        "summary": manifest["validation"], "dataset": ds_report,
        "results": [st.validations[t.task_id].to_dict() for t in tasks]})
    _dump(root / "validation" / "mutation_report.json", {"pairs": st.pairs, "sweep": sweep})
    (root / "validation" / "VALIDATION_REPORT.md").write_text(validation_markdown(manifest, sweep, st.pairs), encoding="utf-8")
    return BuildResult(root, manifest, tasks, answer_hashes)


def validation_markdown(manifest: dict[str, Any], sweep: dict[str, Any], pairs: list[dict[str, Any]]) -> str:
    c, v, d = manifest["counts"], manifest["validation"], manifest["distribution"]
    rows = "\n".join(f"| {m} | {s['applied']} | {s['locality_ok']} | {s['not_applicable']} |"
                     for m, s in sweep["per_mutation"].items())
    rej = "\n".join(f"- `{k}`: {n}" for k, n in v["rejected_by_code"].items()) or "- none"
    return f"""# SafeSight validation report

Seed `{manifest['config']['seed']}` · {c['tasks']} accepted tasks · {c['scenes']} scenes · build {manifest['build_seconds']}s

## Accepted-task integrity
- every accepted task passed all eight checks (schema, evidence, visibility, solvability, robustness, ambiguity, leakage, integrity): **{v['all_checks_passed']}**
- dataset-level duplicate / near-duplicate checks clean: **{v['dataset_checks']}**
- robustness margin: answers are identical at -{manifest['config']['margin_px']}, 0 and +{manifest['config']['margin_px']} px of geometric noise

## Distribution
- capabilities: {d['capability']}
- difficulty: {d['difficulty']}
- reasoning layers: {d['layer']}
- roles: {d['role']}

## Fail-closed rejections during generation
{rej}

## Counterfactual pairs
{c['pairs']} pairs: {c['flip_pairs']} flip pairs (one visual change flips the answer) and {c['control_pairs']} controls (a visual change that must not flip it).

## Mutation locality sweep ({sweep['locality_ok']}/{sweep['applied']} mutations changed only the facts they may change)
| mutation | applied | locality ok | not applicable |
|---|---|---|---|
{rows}

## Reproducibility fingerprints
- task ids: `{manifest['reproducibility']['task_ids_hash'][:16]}`
- answers: `{manifest['reproducibility']['answer_hash'][:16]}`
- scenes: `{manifest['reproducibility']['scene_hash'][:16]}`

## Known limitations
Synthetic top-down scenes isolate visual-reasoning capabilities; they do not certify real-world safety performance.
Image hashes depend on the Pillow version; task ids, scenes and answers do not.
"""
