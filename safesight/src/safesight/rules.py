"""Deterministic rules engine: the single source of truth for every reference answer.

Pure functions only. Nothing here calls a model, renders pixels, or touches the network.

*Tolerance (``tol``)*. Every geometric rule accepts a pixel tolerance. Positive values make
the scene *more obstructive* (zones and obstacles grow); negative values make it *less*
obstructive. The validator evaluates each answer at ``-margin``, ``0`` and ``+margin``; a task
whose answer changes anywhere in that band is rejected as visually ambiguous.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable

from . import geometry as geo
from .domain import (CORRIDOR_DEPTH, CORRIDOR_PAD, DOOR_W, GRID, VIS_COUNT_MIN, WALL, WORKER_RADIUS,
                     BoundingBox, SceneObject, SceneSpec)
from .geometry import Rect

ROUTE_OBSTACLES = ("pallet", "cart", "forklift", "spill")
EXIT_OBSTACLES = ROUTE_OBSTACLES
VIOLATION_CODES = ("BLOCKED_EXIT", "MISSING_PPE", "ZONE_BREACH")


class RuleError(ValueError):
    """The rule cannot be evaluated for this scene/params (e.g. start cell blocked)."""


# --------------------------------------------------------------------------- #
# Lookups and exit geometry
# --------------------------------------------------------------------------- #
def rect_of(o: SceneObject) -> Rect:
    return o.bbox.rect()


def zone_object(scene: SceneSpec) -> SceneObject:
    zones = scene.of_kind("zone")
    if len(zones) != 1:
        raise RuleError(f"expected exactly one exclusion zone, found {len(zones)}")
    return zones[0]


def exit_labels(scene: SceneSpec) -> list[str]:
    return sorted(o.label for o in scene.of_kind("exit"))


def exit_object(scene: SceneSpec, label: str) -> SceneObject:
    o = scene.by_label("exit", label)
    if o is None:
        raise RuleError(f"no exit labelled {label!r}")
    return o


def worker_object(scene: SceneSpec, label: str) -> SceneObject:
    o = scene.by_label("worker", label)
    if o is None:
        raise RuleError(f"no worker labelled {label!r}")
    return o


def pallet_object(scene: SceneSpec, label: str) -> SceneObject:
    o = scene.by_label("pallet", label)
    if o is None:
        raise RuleError(f"no pallet labelled {label!r}")
    return o


def corridor_rect(door: Rect, wall: str, width: int, height: int) -> Rect:
    """The green dashed clearance area in front of an exit door."""
    if wall == "top":
        return (door[0] - CORRIDOR_PAD, WALL, door[2] + CORRIDOR_PAD, WALL + CORRIDOR_DEPTH)
    if wall == "bottom":
        return (door[0] - CORRIDOR_PAD, height - WALL - CORRIDOR_DEPTH, door[2] + CORRIDOR_PAD, height - WALL)
    if wall == "left":
        return (WALL, door[1] - CORRIDOR_PAD, WALL + CORRIDOR_DEPTH, door[3] + CORRIDOR_PAD)
    if wall == "right":
        return (width - WALL - CORRIDOR_DEPTH, door[1] - CORRIDOR_PAD, width - WALL, door[3] + CORRIDOR_PAD)
    raise RuleError(f"unknown wall {wall!r}")


def door_strip_rect(door: Rect, wall: str, width: int, height: int) -> Rect:
    """Where a worker's centre must arrive to stand at the door: fully within the door width and
    one worker-radius in from the wall (the planner keeps centres at least that far from walls)."""
    r, d = WORKER_RADIUS, 2 * GRID
    if wall == "top":
        return (door[0] + r, WALL + r, door[2] - r, WALL + r + d)
    if wall == "bottom":
        return (door[0] + r, height - WALL - r - d, door[2] - r, height - WALL - r)
    if wall == "left":
        return (WALL + r, door[1] + r, WALL + r + d, door[3] - r)
    if wall == "right":
        return (width - WALL - r - d, door[1] + r, width - WALL - r, door[3] - r)
    raise RuleError(f"unknown wall {wall!r}")


def exit_corridor(scene: SceneSpec, label: str) -> Rect:
    o = exit_object(scene, label)
    return corridor_rect(rect_of(o), str(o.attributes["wall"]), scene.width, scene.height)


# --------------------------------------------------------------------------- #
# Atomic facts
# --------------------------------------------------------------------------- #
def worker_foot(w: SceneObject) -> tuple[int, int]:
    b = w.bbox
    return (b.x + b.width // 2, b.y + b.height)


def worker_in_zone(scene: SceneSpec, worker: SceneObject, tol: int = 0) -> bool:
    """A worker is inside the zone when their feet (bottom-centre) are within its border."""
    zone = geo.inflate(rect_of(zone_object(scene)), tol)
    fx, fy = worker_foot(worker)
    return geo.contains_point(zone, fx, fy)


def forklift_in_zone(scene: SceneSpec, forklift: SceneObject, tol: int = 0) -> bool:
    zone = geo.inflate(rect_of(zone_object(scene)), tol)
    cx, cy = geo.center(rect_of(forklift))
    return geo.contains_point(zone, cx, cy)


def any_forklift_in_zone(scene: SceneSpec, tol: int = 0) -> bool:
    return any(forklift_in_zone(scene, f, tol) for f in scene.of_kind("forklift"))


def ppe(worker: SceneObject) -> tuple[bool, bool]:
    return bool(worker.attributes.get("helmet", False)), bool(worker.attributes.get("vest", False))


def ppe_complete(worker: SceneObject) -> bool:
    h, v = ppe(worker)
    return h and v


def obstacles_in_corridor(scene: SceneSpec, label: str, tol: int = 0,
                          removed: Iterable[str] = ()) -> list[str]:
    corridor = exit_corridor(scene, label)
    skip = set(removed)
    hits = []
    for o in scene.objects:
        if o.kind in EXIT_OBSTACLES and o.object_id not in skip:
            if geo.intersects(geo.inflate(rect_of(o), tol), corridor):
                hits.append(o.object_id)
    return sorted(hits)


def exit_obstructed(scene: SceneSpec, label: str, tol: int = 0, removed: Iterable[str] = ()) -> bool:
    return bool(obstacles_in_corridor(scene, label, tol, removed))


def object_in_corridor(scene: SceneSpec, obj: SceneObject, label: str, tol: int = 0) -> bool:
    return geo.intersects(geo.inflate(rect_of(obj), tol), exit_corridor(scene, label))


def violations(scene: SceneSpec, tol: int = 0) -> list[str]:
    found: list[str] = []
    workers = scene.of_kind("worker")
    if any(worker_in_zone(scene, w, tol) for w in workers) and any_forklift_in_zone(scene, tol):
        found.append("ZONE_BREACH")
    if any(not ppe_complete(w) for w in workers):
        found.append("MISSING_PPE")
    if any(exit_obstructed(scene, lab, tol) for lab in exit_labels(scene)):
        found.append("BLOCKED_EXIT")
    return sorted(found)


def visible_fraction(vis: dict[str, dict[str, float]] | None, object_id: str) -> float:
    if vis is None:
        return 1.0
    return float(vis.get(object_id, {}).get("__all__", 0.0))


def count_visible(scene: SceneSpec, kind: str, vis: dict[str, dict[str, float]] | None = None) -> int:
    return sum(1 for o in scene.of_kind(kind) if visible_fraction(vis, o.object_id) >= VIS_COUNT_MIN)


def label_from_flags(flags: dict[str, bool]) -> str:
    a, b = bool(flags.get("A")), bool(flags.get("B"))
    if a and b:
        return "BOTH"
    if a:
        return "A"
    if b:
        return "B"
    return "NEITHER"


# --------------------------------------------------------------------------- #
# Route planning (configuration-space BFS on a coarse grid)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RouteResult:
    status: str                 # "ok" | "start_blocked"
    reachable: bool
    steps: int
    hugs: tuple[str, ...]       # obstacles the shortest route bends around


class _Ctx:
    __slots__ = ("cols", "rows", "blocked", "parent", "depth", "obstacles", "scene")


def _inflated_obstacles(scene: SceneSpec, tol: int, removed: set[str]) -> list[tuple[str, Rect]]:
    d = max(0, WORKER_RADIUS + tol)
    out = []
    for o in scene.objects:
        if o.object_id in removed:
            continue
        if o.kind in ROUTE_OBSTACLES or o.kind == "zone":
            out.append((o.object_id, geo.inflate(rect_of(o), d)))
    return out


def _build_blocked(scene: SceneSpec, obstacles: list[tuple[str, Rect]], tol: int = 0) -> tuple[int, int, bytearray]:
    cols, rows = scene.width // GRID, scene.height // GRID
    blocked = bytearray(cols * rows)
    keep = WALL + max(0, WORKER_RADIUS + tol)          # a worker's centre stays this far from every wall
    for j in range(rows):
        cy = (j + 0.5) * GRID
        outside_y = cy < keep or cy > scene.height - keep
        base = j * cols
        for i in range(cols):
            cx = (i + 0.5) * GRID
            if outside_y or cx < keep or cx > scene.width - keep:
                blocked[base + i] = 1
    for _oid, r in obstacles:
        if geo.is_empty(r):
            continue
        i0, i1 = max(0, math.ceil(r[0] / GRID - 0.5)), min(cols - 1, math.floor(r[2] / GRID - 0.5))
        j0, j1 = max(0, math.ceil(r[1] / GRID - 0.5)), min(rows - 1, math.floor(r[3] / GRID - 0.5))
        for j in range(j0, j1 + 1):
            base = j * cols
            for i in range(i0, i1 + 1):
                blocked[base + i] = 1
    return cols, rows, blocked


def _solve(scene: SceneSpec, worker: SceneObject, tol: int, removed: set[str]) -> _Ctx | None:
    obstacles = _inflated_obstacles(scene, tol, removed)
    cols, rows, blocked = _build_blocked(scene, obstacles, tol)
    fx, fy = worker_foot(worker)
    si, sj = fx // GRID, (fy - 1) // GRID
    if not (0 < si < cols - 1 and 0 < sj < rows - 1) or blocked[sj * cols + si]:
        return None
    start = sj * cols + si
    parent = [-1] * (cols * rows)
    depth = [0] * (cols * rows)
    parent[start] = start
    dq = deque([start])
    diag = ((1, cols), (1, -cols), (-1, cols), (-1, -cols))
    while dq:
        c = dq.popleft()
        dc = depth[c] + 1
        for o in (1, -1, cols, -cols):
            nb = c + o
            if not blocked[nb] and parent[nb] < 0:
                parent[nb] = c
                depth[nb] = dc
                dq.append(nb)
        for a, b in diag:
            nb = c + a + b
            if not blocked[nb] and parent[nb] < 0 and not blocked[c + a] and not blocked[c + b]:
                parent[nb] = c
                depth[nb] = dc
                dq.append(nb)
    ctx = _Ctx()
    ctx.cols, ctx.rows, ctx.blocked, ctx.parent, ctx.depth = cols, rows, blocked, parent, depth
    ctx.obstacles, ctx.scene = obstacles, scene
    return ctx


def _goal_cells(ctx: _Ctx, strip: Rect) -> list[int]:
    cells = []
    for j in range(ctx.rows):
        cy = (j + 0.5) * GRID
        if cy < strip[1] or cy > strip[3]:
            continue
        for i in range(ctx.cols):
            cx = (i + 0.5) * GRID
            if strip[0] <= cx <= strip[2]:
                idx = j * ctx.cols + i
                if not ctx.blocked[idx]:
                    cells.append(idx)
    return cells


def _best_goal(ctx: _Ctx, exit_obj: SceneObject) -> int | None:
    strip = door_strip_rect(rect_of(exit_obj), str(exit_obj.attributes["wall"]), ctx.scene.width, ctx.scene.height)
    best, best_d = None, 10 ** 9
    for idx in _goal_cells(ctx, strip):
        if ctx.parent[idx] >= 0 and ctx.depth[idx] < best_d:
            best, best_d = idx, ctx.depth[idx]
    return best


def _hugs(ctx: _Ctx, goal: int) -> tuple[str, ...]:
    path = []
    c = goal
    while ctx.parent[c] != c:
        path.append(c)
        c = ctx.parent[c]
    path.append(c)
    found: set[str] = set()
    cols = ctx.cols
    for c in path:
        for o in (1, -1, cols, -cols, 1 + cols, 1 - cols, -1 + cols, -1 - cols):
            nb = c + o
            if ctx.blocked[nb]:
                cx, cy = (nb % cols + 0.5) * GRID, (nb // cols + 0.5) * GRID
                for oid, r in ctx.obstacles:
                    if geo.contains_point(r, cx, cy):
                        found.add(oid)
    return tuple(sorted(found))


def analyze_route(scene: SceneSpec, worker_label: str, exit_label: str, *, tol: int = 0,
                  removed: Iterable[str] = (), want_hugs: bool = False) -> RouteResult:
    worker = worker_object(scene, worker_label)
    exit_obj = exit_object(scene, exit_label)
    ctx = _solve(scene, worker, tol, set(removed))
    if ctx is None:
        return RouteResult("start_blocked", False, 0, ())
    goal = _best_goal(ctx, exit_obj)
    if goal is None:
        return RouteResult("ok", False, 0, ())
    hugs = _hugs(ctx, goal) if want_hugs else ()
    return RouteResult("ok", True, ctx.depth[goal], hugs)


def reachable_exits(scene: SceneSpec, worker_label: str, *, tol: int = 0,
                    removed: Iterable[str] = ()) -> dict[str, bool] | None:
    """One BFS, all exits. ``None`` means the worker's start cell is blocked (undecidable)."""
    worker = worker_object(scene, worker_label)
    ctx = _solve(scene, worker, tol, set(removed))
    if ctx is None:
        return None
    return {lab: _best_goal(ctx, exit_object(scene, lab)) is not None for lab in exit_labels(scene)}


def critical_pallets(scene: SceneSpec, worker_label: str, exit_label: str, tol: int = 0) -> list[str]:
    """Labelled pallets whose individual removal makes an unreachable exit reachable."""
    base = analyze_route(scene, worker_label, exit_label, tol=tol)
    if base.status != "ok" or base.reachable:
        return []
    out = []
    for p in scene.of_kind("pallet"):
        if analyze_route(scene, worker_label, exit_label, tol=tol, removed=(p.object_id,)).reachable:
            out.append(p.object_id)
    return sorted(out)


# --------------------------------------------------------------------------- #
# Counterfactuals (applied symbolically on the scene graph)
# --------------------------------------------------------------------------- #
def apply_counterfactual(scene: SceneSpec, params: dict[str, Any]) -> SceneSpec:
    variant = params.get("variant")
    if variant in ("route", "exit"):
        pallet = pallet_object(scene, str(params["remove"]))
        objs = [o for o in scene.objects if o.object_id != pallet.object_id]
    elif variant == "ppe":
        target = worker_object(scene, str(params["worker"]))
        objs = []
        for o in scene.objects:
            if o.object_id == target.object_id:
                attrs = dict(o.attributes)
                attrs["helmet"], attrs["vest"] = True, True
                if attrs.get("helmet_color", "none") == "none":
                    attrs["helmet_color"] = "white"
                o = SceneObject(o.object_id, o.kind, o.bbox, attrs, o.z_index)
            objs.append(o)
    else:
        raise RuleError(f"unknown counterfactual variant {variant!r}")
    return scene.with_objects(objs, scene_id=scene.scene_id + "~cf")


# --------------------------------------------------------------------------- #
# Answer derivation
# --------------------------------------------------------------------------- #
def derive_answer(scene: SceneSpec, capability: str, params: dict[str, Any] | None = None,
                  vis: dict[str, dict[str, float]] | None = None, tol: int = 0) -> Any:
    """Compute the reference answer for ``capability`` + ``params`` on ``scene``."""
    params = params or {}
    if capability == "count_visible":
        return count_visible(scene, str(params["kind"]), vis)

    if capability == "attribute":
        helmet, vest = ppe(worker_object(scene, str(params["worker"])))
        attr = params["attr"]
        if attr == "helmet":
            return helmet
        if attr == "vest":
            return vest
        if attr == "both":
            return helmet and vest
        raise RuleError(f"unknown attribute {attr!r}")

    if capability == "relation":
        sub = params["subtype"]
        if sub == "worker_in_zone":
            return worker_in_zone(scene, worker_object(scene, str(params["worker"])), tol)
        if sub == "any_forklift_in_zone":
            return any_forklift_in_zone(scene, tol)
        if sub == "pallet_in_corridor":
            return object_in_corridor(scene, pallet_object(scene, str(params["pallet"])), str(params["exit"]), tol)
        if sub == "exit_obstructed":
            return exit_obstructed(scene, str(params["exit"]), tol)
        raise RuleError(f"unknown relation subtype {sub!r}")

    if capability == "comparison":
        flags = {lab: exit_obstructed(scene, lab, tol) for lab in ("A", "B")}
        if params["mode"] == "clear":
            flags = {k: not v for k, v in flags.items()}
        elif params["mode"] != "blocked":
            raise RuleError(f"unknown comparison mode {params['mode']!r}")
        return label_from_flags(flags)

    if capability == "hazard_rule":
        found = violations(scene, tol)
        return {"unsafe": bool(found), "violations": found}

    if capability == "reachability":
        if params["mode"] == "bool":
            r = analyze_route(scene, str(params["worker"]), str(params["exit"]), tol=tol)
            if r.status != "ok":
                raise RuleError("start_blocked")
            return r.reachable
        if params["mode"] == "label":
            reach = reachable_exits(scene, str(params["worker"]), tol=tol)
            if reach is None:
                raise RuleError("start_blocked")
            return label_from_flags(reach)
        raise RuleError(f"unknown reachability mode {params['mode']!r}")

    if capability == "counterfactual":
        mutated = apply_counterfactual(scene, params)
        variant = params["variant"]
        if variant == "route":
            r = analyze_route(mutated, str(params["worker"]), str(params["exit"]), tol=tol)
            if r.status != "ok":
                raise RuleError("start_blocked")
            return r.reachable
        if variant == "exit":
            return exit_obstructed(mutated, str(params["exit"]), tol)
        if variant == "ppe":
            return bool(violations(mutated, tol))

    raise RuleError(f"unsupported capability {capability!r}")


# --------------------------------------------------------------------------- #
# Derived facts and relations (stored beside each scene; used by locality tests)
# --------------------------------------------------------------------------- #
def derive_facts(scene: SceneSpec, tol: int = 0) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    for kind in ("worker", "forklift", "pallet", "cart", "spill"):
        facts[f"count:{kind}"] = len(scene.of_kind(kind))
    labels = exit_labels(scene)
    for w in scene.of_kind("worker"):
        facts[f"in_zone:{w.label}"] = worker_in_zone(scene, w, tol)
        h, v = ppe(w)
        facts[f"ppe:{w.label}:helmet"], facts[f"ppe:{w.label}:vest"] = h, v
    facts["forklift_in_zone:any"] = any_forklift_in_zone(scene, tol)
    for lab in labels:
        facts[f"exit_obstructed:{lab}"] = exit_obstructed(scene, lab, tol)
        for p in scene.of_kind("pallet"):
            facts[f"pallet_in_corridor:{p.label}:{lab}"] = object_in_corridor(scene, p, lab, tol)
    facts["violations"] = violations(scene, tol)
    for w in scene.of_kind("worker"):
        reach = reachable_exits(scene, w.label, tol=tol)
        for lab in labels:
            facts[f"reach:{w.label}:{lab}"] = None if reach is None else reach[lab]
    return facts


def compute_relations(scene: SceneSpec) -> tuple[dict[str, str], ...]:
    rel: list[dict[str, str]] = []
    zone = zone_object(scene)
    for o in scene.objects:
        if o.kind == "worker" and worker_in_zone(scene, o):
            rel.append({"type": "inside_zone", "subject": o.object_id, "object": zone.object_id})
        if o.kind == "forklift" and forklift_in_zone(scene, o):
            rel.append({"type": "inside_zone", "subject": o.object_id, "object": zone.object_id})
    for lab in exit_labels(scene):
        ex = exit_object(scene, lab)
        for oid in obstacles_in_corridor(scene, lab):
            rel.append({"type": "obstructs", "subject": oid, "object": ex.object_id})
    return tuple(rel)


def facts_diff(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Keys whose values differ (or exist on one side only)."""
    keys = set(a) | set(b)
    return sorted(k for k in keys if a.get(k, "<absent>") != b.get(k, "<absent>"))
