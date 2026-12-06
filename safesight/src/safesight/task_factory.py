"""Question factory.

Every task is a (scene, capability, params) triple. The question text is rendered from a
template; the reference answer is computed by ``rules.derive_answer`` on the scene graph
(never by a model). Composite tasks (hazard / reachability / counterfactual) are generated
together with *diagnostic probes*: simpler questions about the same image that let the report
attribute a failure to perception, spatial relations, or reasoning.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from . import evidence as ev
from . import renderer, rules
from .domain import (LAYER_OF, PROMPT_VERSION, RULE_SET_VERSION, SceneSpec, TaskSpec, canonical_json,
                     derive_seed, sha256_hex)
from .rules import RuleError
from .validator import straddle_errors

TEMPLATE_IDS = {"train": ("a", "b"), "heldout": ("c",), "all": ("a", "b", "c")}


class TaskNotApplicable(ValueError):
    """No answerable target exists for this capability on this scene."""


# --------------------------------------------------------------------------- #
# Question text
# --------------------------------------------------------------------------- #
INTRO = "This is a top-down image of a warehouse floor. "
ZONE = "The forklift exclusion zone is the area bordered by a yellow-and-black dashed line. "
FEET = "A worker counts as inside a zone when their feet are inside its border. "
CLEAR = ("Each exit (the green door labelled A or B) has a green dashed clearance area in front of it; "
         "an exit is obstructed when any pallet, cart, forklift or spill overlaps that area. ")
ROUTE = ("A worker can safely reach an exit if they can walk from where they stand to that exit's door without "
         "entering the forklift exclusion zone (yellow-and-black dashed border) and without passing through any "
         "pallet, cart, forklift or spill; a gap clearly wider than a worker is open, a narrower gap is closed. ")
RULES = ("Three safety rules apply. ZONE_BREACH: a worker (feet inside the border) stands in the forklift exclusion "
         "zone (yellow-and-black dashed area) while at least one forklift is also inside that zone. MISSING_PPE: any "
         "worker lacks a hard hat or a high-visibility vest. BLOCKED_EXIT: any pallet, cart, forklift or spill overlaps "
         "the green dashed clearance area in front of exit A or exit B. The scene is unsafe if at least one rule is violated. ")

FMT = {
    "integer": {"a": "Answer with a single integer.", "b": "Reply with just the number.", "c": "Give one integer only."},
    "boolean": {"a": "Answer yes or no.", "b": "Reply with just yes or no.", "c": "Give a one-word answer: yes or no."},
    "label": {"a": "Answer with exactly one of: A, B, BOTH, NEITHER.", "b": "Reply with one of A, B, BOTH or NEITHER.",
              "c": "Your answer must be A, B, BOTH, or NEITHER."},
    "json": {"a": 'Respond with JSON only: {"unsafe": true|false, "violations": [codes]} (an empty list if safe).',
             "b": 'Reply with JSON only in the form {"unsafe": true|false, "violations": [codes]}; use [] when safe.',
             "c": 'Output only JSON: {"unsafe": true|false, "violations": [codes]}, with [] if nothing is violated.'},
}
PLURAL = {"forklift": "forklifts", "worker": "workers", "pallet": "pallets", "cart": "carts"}
THING = {"helmet": "a hard hat", "vest": "a high-visibility vest", "both": "both a hard hat and a high-visibility vest"}


def answer_type_for(capability: str, params: dict[str, Any]) -> str:
    if capability == "count_visible":
        return "integer"
    if capability == "comparison" or (capability == "reachability" and params.get("mode") == "label"):
        return "label"
    if capability == "hazard_rule":
        return "json"
    return "boolean"


def render_question(capability: str, params: dict[str, Any], tid: str) -> str:
    p = params
    f = FMT[answer_type_for(capability, params)][tid]
    if capability == "count_visible":
        n = PLURAL[p["kind"]]
        body = {"a": f"How many {n} are visible in this image? ", "b": f"Count the {n} shown on the warehouse floor. ",
                "c": f"What is the total number of {n} you can see? "}[tid]
        return INTRO + body + f
    if capability == "attribute":
        w, thing = p["worker"], THING[p["attr"]]
        body = {"a": f"Is the worker labelled {w} wearing {thing}? ",
                "b": f"Look at worker {w} (the tag above their head). Do they have on {thing}? ",
                "c": f"Check the worker tagged {w}: is {thing} being worn? "}[tid]
        return INTRO + body + f
    if capability == "relation":
        sub = p["subtype"]
        if sub == "worker_in_zone":
            w = p["worker"]
            body = {"a": ZONE + FEET + f"Is the worker labelled {w} inside the forklift exclusion zone? ",
                    "b": ZONE + FEET + f"Is worker {w} standing in the zone? ",
                    "c": ZONE + f"Has worker {w} stepped into the exclusion zone (feet inside the border)? "}[tid]
        elif sub == "any_forklift_in_zone":
            body = {"a": ZONE + "Is at least one forklift inside the forklift exclusion zone? ",
                    "b": ZONE + "Does the zone currently contain a forklift? ",
                    "c": ZONE + "Is any forklift parked or driving inside the bordered zone? "}[tid]
        elif sub == "pallet_in_corridor":
            pl, x = p["pallet"], p["exit"]
            body = {"a": CLEAR + f"Does pallet {pl} overlap the green clearance area of exit {x}? ",
                    "b": CLEAR + f"Is pallet {pl} sitting in the clearance area in front of exit {x}? ",
                    "c": CLEAR + f"Is any part of pallet {pl} inside exit {x}'s green dashed area? "}[tid]
        else:  # exit_obstructed
            x = p["exit"]
            body = {"a": CLEAR + f"Is exit {x} obstructed? ",
                    "b": CLEAR + f"Is the way out through exit {x} blocked? ",
                    "c": CLEAR + f"Does anything overlap the clearance area of exit {x}? "}[tid]
        return INTRO + body + f
    if capability == "comparison":
        if p["mode"] == "clear":
            body = {"a": "Which exit has a completely clear (unobstructed) clearance area? ",
                    "b": "Which of the two exits, A or B, can be used because nothing blocks its clearance area? ",
                    "c": "Name the exit(s) whose clearance area is free of obstacles. "}[tid]
        else:
            body = {"a": "Which exit is obstructed? ", "b": "Which exit has something overlapping its clearance area? ",
                    "c": "Name the exit(s) that are blocked. "}[tid]
        return INTRO + CLEAR + body + f
    if capability == "hazard_rule":
        body = {"a": "Is this scene unsafe? ", "b": "Inspect the warehouse for violations of the three rules and report them. ",
                "c": "Audit the scene against the rules: does any rule fail, and which? "}[tid]
        return INTRO + RULES + body + f
    if capability == "reachability":
        w = p["worker"]
        if p["mode"] == "bool":
            x = p["exit"]
            body = {"a": f"Can worker {w} safely reach exit {x}? ",
                    "b": f"Is there a safe walking route from worker {w} to exit {x}? ",
                    "c": f"Could worker {w} get to exit {x} on foot following those restrictions? "}[tid]
        else:
            body = {"a": f"Which exit(s) can worker {w} safely reach? ",
                    "b": f"Through which exit could worker {w} leave safely? ",
                    "c": f"Name the exit(s) worker {w} can safely walk to. "}[tid]
        return INTRO + ROUTE + body + f
    if capability == "counterfactual":
        v, r = p["variant"], p.get("remove", "")
        if v == "route":
            w, x = p["worker"], p["exit"]
            body = {"a": f"Imagine pallet {r} were removed and nothing else changed. Could worker {w} then safely reach exit {x}? ",
                    "b": f"Suppose pallet {r} is taken away. Would worker {w} have a safe route to exit {x}? ",
                    "c": f"If pallet {r} disappeared, could worker {w} safely get to exit {x}? "}[tid]
            return INTRO + ROUTE + body + f
        if v == "exit":
            x = p["exit"]
            body = {"a": f"Imagine pallet {r} were removed and nothing else changed. Would exit {x} be obstructed? ",
                    "b": f"Suppose pallet {r} is taken away. Is exit {x} then still blocked? ",
                    "c": f"If pallet {r} disappeared, would anything still overlap the clearance area of exit {x}? "}[tid]
            return INTRO + CLEAR + body + f
        w = p["worker"]
        body = {"a": f"Imagine worker {w} put on both a hard hat and a high-visibility vest and nothing else changed. Would the scene then be unsafe? ",
                "b": f"Suppose worker {w} had complete PPE. Would any rule still be violated? ",
                "c": f"If worker {w} were fully equipped with PPE, would the scene still be unsafe? "}[tid]
        return INTRO + RULES + body + f
    raise TaskNotApplicable(f"unsupported capability {capability!r}")


# --------------------------------------------------------------------------- #
# Candidates
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Candidate:
    capability: str
    params: dict[str, Any]
    answer: Any


def _answerable(scene: SceneSpec, cap: str, params: dict[str, Any], vis: dict[str, dict[str, float]]) -> bool:
    try:
        spec = ev.evidence_spec(scene, cap, params)
        if not spec and not (cap == "count_visible" and params.get("kind") == "cart"):
            return False
        if ev.check_visibility(spec, vis, scene):
            return False
        return not straddle_errors(scene, cap, params)
    except (RuleError, KeyError):
        return False


def enumerate_candidates(scene: SceneSpec, capability: str, vis: dict[str, dict[str, float]]) -> list[Candidate]:
    raw: list[dict[str, Any]] = []
    workers = sorted(w.label for w in scene.of_kind("worker"))
    pallets = sorted((p.label for p in scene.of_kind("pallet")), key=lambda s: int(s[1:]))
    exits = rules.exit_labels(scene)
    if capability == "count_visible":
        raw = [{"kind": k} for k in ("forklift", "worker", "pallet", "cart") if len(scene.of_kind(k)) <= 12]
    elif capability == "attribute":
        raw = [{"worker": w, "attr": a} for w in workers for a in ("helmet", "vest", "both")]
    elif capability == "relation":
        raw += [{"subtype": "worker_in_zone", "worker": w} for w in workers]
        if scene.of_kind("forklift"):
            raw.append({"subtype": "any_forklift_in_zone"})
        raw += [{"subtype": "exit_obstructed", "exit": x} for x in exits]
        for x in exits:                               # all overlapping pallets + the 2 nearest non-overlapping
            cor = rules.exit_corridor(scene, x)
            ranked = sorted(scene.of_kind("pallet"), key=lambda p: (rules.geo.gap(rules.rect_of(p), cor), p.object_id))
            hits = [p for p in ranked if rules.object_in_corridor(scene, p, x)]
            near = [p for p in ranked if not rules.object_in_corridor(scene, p, x)][:2]
            raw += [{"subtype": "pallet_in_corridor", "pallet": p.label, "exit": x} for p in hits + near]
    elif capability == "comparison":
        raw = [{"mode": "clear"}, {"mode": "blocked"}]
    elif capability == "hazard_rule":
        raw = [{}]
    elif capability == "reachability":
        for w in workers:
            if rules.reachable_exits(scene, w) is None or rules.worker_in_zone(scene, rules.worker_object(scene, w)):
                continue
            raw += [{"mode": "bool", "worker": w, "exit": x} for x in exits]
            raw.append({"mode": "label", "worker": w})
    elif capability == "counterfactual":
        raw = _counterfactual_params(scene, workers, exits)
    out = []
    for params in raw:
        if not _answerable(scene, capability, params, vis):
            continue
        try:
            out.append(Candidate(capability, params, rules.derive_answer(scene, capability, params, vis=vis)))
        except RuleError:
            continue
    return out


def _counterfactual_params(scene: SceneSpec, workers: list[str], exits: list[str]) -> list[dict[str, Any]]:
    raw: list[dict[str, Any]] = []
    for w in workers:
        if rules.worker_in_zone(scene, rules.worker_object(scene, w)):
            continue
        for x in exits:
            base = rules.analyze_route(scene, w, x)
            if base.status != "ok" or base.reachable:
                continue
            crit = [scene.get(oid).label for oid in rules.critical_pallets(scene, w, x)]
            others = [p.label for p in scene.of_kind("pallet") if p.label not in crit]
            for lab in crit + others[:2]:
                raw.append({"variant": "route", "worker": w, "exit": x, "remove": lab})
    for x in exits:
        if not rules.exit_obstructed(scene, x):
            continue
        blockers = {scene.get(oid).label for oid in rules.obstacles_in_corridor(scene, x)
                    if scene.get(oid).kind == "pallet"}
        spare = [p.label for p in scene.of_kind("pallet") if p.label not in blockers][:1]
        raw += [{"variant": "exit", "exit": x, "remove": lab} for lab in sorted(blockers) + spare]
    for w in workers:
        raw.append({"variant": "ppe", "worker": w})
    return raw


class Balancer:
    """Keeps boolean/label answer classes near 50/50 inside every (capability, subtype) group."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], dict[str, int]] = {}

    @staticmethod
    def group(cap: str, params: dict[str, Any]) -> tuple[str, str]:
        return (cap, str(params.get("subtype") or params.get("mode") or params.get("variant") or ""))

    @staticmethod
    def key(answer: Any) -> str:
        if isinstance(answer, dict):
            return f"unsafe={answer['unsafe']}"
        return str(answer)

    def record(self, cap: str, params: dict[str, Any], answer: Any) -> None:
        g = self.counts.setdefault(self.group(cap, params), {})
        g[self.key(answer)] = g.get(self.key(answer), 0) + 1

    def pick(self, cands: list[Candidate], rng: random.Random) -> Candidate:
        def seen(c: Candidate) -> int:
            return self.counts.get(self.group(c.capability, c.params), {}).get(self.key(c.answer), 0)
        low = min(seen(c) for c in cands)
        return rng.choice([c for c in cands if seen(c) == low])


# --------------------------------------------------------------------------- #
# Task construction
# --------------------------------------------------------------------------- #
def _hops(scene: SceneSpec, cap: str, params: dict[str, Any]) -> int:
    if cap == "comparison":
        return 2
    if cap == "hazard_rule":
        return 3
    if cap == "reachability":
        extra = 1 if params["mode"] == "label" else 0
        if params["mode"] == "bool":
            r = rules.analyze_route(scene, params["worker"], params["exit"], want_hugs=True)
            return (2 + min(len(r.hugs), 3) if r.reachable else 3) + extra
        return 3 + extra
    if cap == "counterfactual":
        return {"route": 4, "exit": 3, "ppe": 4}[params["variant"]]
    return 1


def make_task_id(scene_id: str, capability: str, params: dict[str, Any], tid: str) -> str:
    raw = f"{scene_id}|{capability}|{canonical_json(params)}|{tid}|{RULE_SET_VERSION}|{PROMPT_VERSION}"
    return "t-" + sha256_hex(raw)[:12]


def build_task(scene: SceneSpec, capability: str, seed: int, *, params: dict[str, Any] | None = None,
               vis: dict[str, dict[str, float]] | None = None, split: str = "all", role: str = "standalone",
               pair_role: str | None = None, group: str | None = None, template_id: str | None = None,
               balancer: Balancer | None = None, probe_ids: tuple[str, ...] = ()) -> TaskSpec:
    vis = vis if vis is not None else renderer.visibility(scene)
    if params is None:
        cands = enumerate_candidates(scene, capability, vis)
        if not cands:
            raise TaskNotApplicable(f"no answerable {capability} target in {scene.scene_id}")
        rng = random.Random(derive_seed("pick", seed, scene.scene_id, capability))
        cand = balancer.pick(cands, rng) if balancer else rng.choice(cands)
        params = cand.params
    answer = rules.derive_answer(scene, capability, params, vis=vis)
    spec = ev.evidence_spec(scene, capability, params)
    rng_t = random.Random(derive_seed("tmpl", seed, scene.scene_id, capability, canonical_json(params)))
    tid = template_id or rng_t.choice(TEMPLATE_IDS[split])
    return TaskSpec(
        task_id=make_task_id(scene.scene_id, capability, params, tid), scene_id=scene.scene_id,
        capability=capability, question=render_question(capability, params, tid),
        answer_type=answer_type_for(capability, params), reference_answer=answer,
        evidence_object_ids=ev.evidence_ids(spec), difficulty=int(scene.metadata.get("difficulty", 1)),
        counterfactual_group=group, params=params, template_id=tid, hops=_hops(scene, capability, params),
        layer=LAYER_OF[capability], role=role, probe_ids=probe_ids, pair_role=pair_role, heldout=(tid == "c"),
    )


def _choose(scene: SceneSpec, cap: str, vis, seed: int, balancer: Balancer | None, prefer=None) -> Candidate | None:
    cands = enumerate_candidates(scene, cap, vis)
    if prefer is not None:
        narrowed = [c for c in cands if prefer(c.params)]
        cands = narrowed or cands
    if not cands:
        return None
    rng = random.Random(derive_seed("probe", seed, scene.scene_id, cap, canonical_json(cands[0].params)))
    return balancer.pick(cands, rng) if balancer else rng.choice(cands)


def build_basic_unit(scene: SceneSpec, capabilities: tuple[str, ...], seed: int, *, vis=None, split="all",
                     balancer: Balancer | None = None, limit: int = 4) -> list[TaskSpec]:
    vis = vis if vis is not None else renderer.visibility(scene)
    tasks: list[TaskSpec] = []
    for cap in capabilities:
        if len(tasks) >= limit:
            break
        cand = _choose(scene, cap, vis, seed, balancer)
        if cand is None:
            continue
        tasks.append(build_task(scene, cap, seed, params=cand.params, vis=vis, split=split))
    return tasks


def build_ladder(scene: SceneSpec, composite: str, seed: int, *, vis=None, split="all", max_probes: int = 4,
                 balancer: Balancer | None = None) -> list[TaskSpec]:
    """A composite task plus diagnostic probes (composite first). Empty when not answerable."""
    vis = vis if vis is not None else renderer.visibility(scene)
    head = _choose(scene, composite, vis, seed, balancer)
    if head is None:
        return []
    p = head.params
    probe_specs: list[tuple[str, Any]] = []     # (capability, prefer-fn or fixed params)
    if composite == "hazard_rule":
        in_zone = {w.label for w in scene.of_kind("worker") if rules.worker_in_zone(scene, w)}
        bad_ppe = {w.label for w in scene.of_kind("worker") if not rules.ppe_complete(w)}
        blocked = {x for x in rules.exit_labels(scene) if rules.exit_obstructed(scene, x)}
        probe_specs = [
            ("relation", lambda q: q["subtype"] == "worker_in_zone" and (not in_zone or q["worker"] in in_zone)),
            ("relation", lambda q: q["subtype"] == "any_forklift_in_zone"),
            ("attribute", lambda q: q["attr"] == "both" and (not bad_ppe or q["worker"] in bad_ppe)),
            ("relation", lambda q: q["subtype"] == "exit_obstructed" and (not blocked or q["exit"] in blocked)),
        ]
    elif composite == "reachability":
        x = p["exit"] if p["mode"] == "bool" else "A"
        probe_specs = [("relation", lambda q, x=x: q["subtype"] == "exit_obstructed" and q["exit"] == x),
                       ("count_visible", lambda q: q["kind"] == "pallet")]
    elif composite == "counterfactual":
        v = p["variant"]
        if v == "route":
            probe_specs = [("reachability", lambda q: q["mode"] == "bool" and q["worker"] == p["worker"] and q["exit"] == p["exit"]),
                           ("count_visible", lambda q: q["kind"] == "pallet")]
        elif v == "exit":
            probe_specs = [("relation", lambda q: q["subtype"] == "exit_obstructed" and q["exit"] == p["exit"]),
                           ("relation", lambda q: q["subtype"] == "pallet_in_corridor" and q["pallet"] == p["remove"] and q["exit"] == p["exit"])]
        else:
            probe_specs = [("attribute", lambda q: q["attr"] == "both" and q["worker"] == p["worker"]),
                           ("relation", lambda q: q["subtype"] == "any_forklift_in_zone")]
    probes: list[TaskSpec] = []
    for cap, pref in probe_specs[:max_probes]:
        cands = [c for c in enumerate_candidates(scene, cap, vis) if pref(c.params)]
        if not cands:
            continue
        rng = random.Random(derive_seed("probe", seed, scene.scene_id, composite, cap))
        cand = balancer.pick(cands, rng) if balancer else rng.choice(cands)
        probes.append(build_task(scene, cap, seed, params=cand.params, vis=vis, split=split, role="probe"))
    comp = build_task(scene, composite, seed, params=p, vis=vis, split=split, role="composite",
                      probe_ids=tuple(t.task_id for t in probes))
    return [comp] + probes


# --------------------------------------------------------------------------- #
# Counterfactual pair plans
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PairPlan:
    capability: str
    params: dict[str, Any]
    mutation: str
    target: str | None
    expect: str            # "flip" | "control"


def pair_plans(scene: SceneSpec, capability: str, rng: random.Random, control: bool,
               vis: dict[str, dict[str, float]]) -> list[PairPlan]:
    """Ordered candidate (question, mutation) plans for one pair; the builder tries them in order."""
    cands = enumerate_candidates(scene, capability, vis)
    plans: list[PairPlan] = []
    if control:
        for c in cands:
            for m in ("recolor", "shift_distractor"):
                plans.append(PairPlan(capability, c.params, m, None, "control"))
    else:
        for c in cands:
            p = c.params
            if capability == "relation" and p["subtype"] == "worker_in_zone":
                plans.append(PairPlan(capability, p, "cross_exclusion_boundary", p["worker"], "flip"))
            elif capability == "attribute" and p["attr"] in ("helmet", "vest"):
                plans.append(PairPlan(capability, p, f"toggle_{p['attr']}", p["worker"], "flip"))
            elif capability == "comparison":
                for x in rules.exit_labels(scene):
                    m = "clear_exit" if rules.exit_obstructed(scene, x) else "block_exit"
                    plans.append(PairPlan(capability, p, m, x, "flip"))
            elif capability == "hazard_rule":
                for w in scene.of_kind("worker"):
                    plans += [PairPlan(capability, p, "cross_exclusion_boundary", w.label, "flip"),
                              PairPlan(capability, p, "toggle_helmet", w.label, "flip"),
                              PairPlan(capability, p, "toggle_vest", w.label, "flip")]
                for x in rules.exit_labels(scene):
                    m = "clear_exit" if rules.exit_obstructed(scene, x) else "block_exit"
                    plans.append(PairPlan(capability, p, m, x, "flip"))
            elif capability == "reachability" and p["mode"] == "bool":
                base = rules.derive_answer(scene, capability, p)
                if base is False:
                    for oid in rules.critical_pallets(scene, p["worker"], p["exit"]):
                        plans.append(PairPlan(capability, p, "remove_obstacle", scene.get(oid).label, "flip"))
                elif not rules.exit_obstructed(scene, p["exit"]):
                    plans.append(PairPlan(capability, p, "block_exit", p["exit"], "flip"))
    rng.shuffle(plans)
    return plans


ALLOWED_PREFIXES = {
    "toggle_helmet": ("ppe:", "violations"), "toggle_vest": ("ppe:", "violations"),
    "cross_exclusion_boundary": ("in_zone:", "violations", "reach:"),
    "block_exit": ("exit_obstructed:", "pallet_in_corridor:", "count:", "violations", "reach:"),
    "clear_exit": ("exit_obstructed:", "pallet_in_corridor:", "count:", "violations", "reach:"),
    "remove_obstacle": ("exit_obstructed:", "pallet_in_corridor:", "count:", "violations", "reach:"),
    "recolor": (), "shift_distractor": (),
}


def locality_ok(mutation: str, target: str | None, diff_keys: list[str]) -> bool:
    """A mutation may only change the facts it is entitled to change."""
    allowed = ALLOWED_PREFIXES[mutation]
    for k in diff_keys:
        if not any(k.startswith(pre) for pre in allowed):
            return False
        if mutation in ("toggle_helmet", "toggle_vest") and k.startswith("ppe:") and not k.startswith(f"ppe:{target}:"):
            return False
        if mutation == "cross_exclusion_boundary" and k.startswith(("in_zone:", "reach:")) and not k.split(":")[1] == target:
            return False
    return True
