import math

import pytest

from conftest import make_scene, obj, room
from safesight import geometry as geo
from safesight import rules
from safesight.domain import GRID, WALL, WORKER_RADIUS
from safesight.rules import RuleError
from safesight.scene_factory import generate_scene


def test_worker_in_zone_uses_feet_and_tolerance():
    zone_in = obj("worker_2", "worker", 600, 300, 32, 56, label="W2", helmet=True, vest=True)
    s = room([zone_in])
    w2 = s.by_label("worker", "W2")
    assert rules.worker_in_zone(s, w2) and not rules.worker_in_zone(s, s.by_label("worker", "W1"))
    edge = room([obj("worker_2", "worker", 600, 330, 32, 56, label="W2", helmet=True, vest=True)])   # feet 4px inside
    w = edge.by_label("worker", "W2")
    assert rules.worker_in_zone(edge, w, 0) and not rules.worker_in_zone(edge, w, -8) and rules.worker_in_zone(edge, w, 8)


def test_violations_and_hazard_answer():
    clean = room()
    assert rules.derive_answer(clean, "hazard_rule") == {"unsafe": False, "violations": []}
    no_helmet = room([obj("worker_2", "worker", 400, 450, 32, 56, label="W2", helmet=False, vest=True)])
    assert rules.derive_answer(no_helmet, "hazard_rule") == {"unsafe": True, "violations": ["MISSING_PPE"]}
    worker_in = obj("worker_2", "worker", 600, 300, 32, 56, label="W2", helmet=True, vest=True)
    fork_in = obj("forklift_2", "forklift", 540, 240, 92, 56, heading="E", color="red")
    assert rules.violations(room([worker_in])) == []                       # zone idle: no forklift inside
    assert rules.violations(room([worker_in, fork_in])) == ["ZONE_BREACH"]
    blocked = room([worker_in, fork_in], a_blocked=True)
    assert rules.violations(blocked) == ["BLOCKED_EXIT", "ZONE_BREACH"]


def test_exit_obstruction_comparison_labels():
    assert rules.derive_answer(room(), "comparison", {"mode": "clear"}) == "BOTH"
    assert rules.derive_answer(room(), "comparison", {"mode": "blocked"}) == "NEITHER"
    s = room(a_blocked=True)
    assert rules.derive_answer(s, "comparison", {"mode": "clear"}) == "B"
    assert rules.derive_answer(s, "comparison", {"mode": "blocked"}) == "A"
    spill = obj("spill_1", "spill", 920 - 100, 300, 64, 40)
    assert rules.exit_obstructed(room([spill]), "B")


def test_touching_does_not_obstruct_and_tolerance_does():
    cor = rules.exit_corridor(room(), "A")
    near = room([obj("pallet_1", "pallet", cor[2] + 4, 60, 64, 44, label="P1")])
    assert not rules.exit_obstructed(near, "A", 0) and rules.exit_obstructed(near, "A", 8)


def test_attribute_answers():
    s = room([obj("worker_2", "worker", 400, 450, 32, 56, label="W2", helmet=True, vest=False)])
    assert rules.derive_answer(s, "attribute", {"worker": "W2", "attr": "helmet"}) is True
    assert rules.derive_answer(s, "attribute", {"worker": "W2", "attr": "vest"}) is False
    assert rules.derive_answer(s, "attribute", {"worker": "W2", "attr": "both"}) is False
    with pytest.raises(RuleError):
        rules.derive_answer(s, "attribute", {"worker": "W9", "attr": "both"})


def test_count_visible_filters_by_visibility():
    s = room()
    assert rules.derive_answer(s, "count_visible", {"kind": "forklift"}) == 1
    vis = {"forklift_1": {"__all__": 0.1}}
    assert rules.derive_answer(s, "count_visible", {"kind": "forklift"}, vis=vis) == 0


def test_route_open_room_reachable_and_blocked_exit_not():
    open_room = room()
    assert rules.derive_answer(open_room, "reachability", {"mode": "bool", "worker": "W1", "exit": "A"}) is True
    assert rules.derive_answer(open_room, "reachability", {"mode": "label", "worker": "W1"}) == "BOTH"
    blocked = room(a_blocked=True)
    assert rules.derive_answer(blocked, "reachability", {"mode": "bool", "worker": "W1", "exit": "A"}) is False
    assert rules.derive_answer(blocked, "reachability", {"mode": "label", "worker": "W1"}) == "B"


def pen(gap: bool):
    cx, cy, ix, iy, th = 300, 340, 52, 64, 44
    rects = []
    for k in range(3):
        rects += [(f"t{k}", cx - 96 + 64 * k, cy - iy - th, 64, 44), (f"b{k}", cx - 96 + 64 * k, cy + iy, 64, 44)]
    for k in range(2):
        rects += [(f"l{k}", cx - 96, cy - iy + 64 * k, 44, 64), (f"r{k}", cx + ix, cy - iy + 64 * k, 44, 64)]
    objs = [obj(f"pallet_{n}", "pallet", x, y, w, h, label=f"P{n}") for n, (_, x, y, w, h) in enumerate(
        [r for r in rects if not (gap and r[0] == "t1")], start=1)]
    worker = obj("worker_1", "worker", cx - 16, cy - 28, 32, 56, label="W1", helmet=True, vest=True)
    base = room()
    keep = [o for o in base.objects if o.kind != "worker"]
    return make_scene(keep + objs + [worker])


def test_closed_pen_traps_the_worker_and_open_pen_does_not():
    assert rules.reachable_exits(pen(False), "W1") == {"A": False, "B": False}
    assert rules.reachable_exits(pen(True), "W1") == {"A": True, "B": True}


def test_critical_pallet_and_counterfactual():
    s = room(a_blocked=True)
    assert rules.critical_pallets(s, "W1", "A") == ["pallet_1"]
    p = {"variant": "route", "worker": "W1", "exit": "A", "remove": "P1"}
    assert rules.derive_answer(s, "counterfactual", p) is True
    assert rules.derive_answer(s, "counterfactual", {"variant": "exit", "exit": "A", "remove": "P1"}) is False
    spare = room([obj("pallet_2", "pallet", 400, 480, 64, 44, label="P2")], a_blocked=True)
    assert rules.derive_answer(spare, "counterfactual", {"variant": "exit", "exit": "A", "remove": "P2"}) is True
    ppe = room([obj("worker_2", "worker", 400, 450, 32, 56, label="W2", helmet=False, vest=True)])
    assert rules.derive_answer(ppe, "counterfactual", {"variant": "ppe", "worker": "W2"}) is False
    assert rules.derive_answer(ppe, "hazard_rule")["unsafe"] is True
    assert s.get("pallet_1")                                               # original scene is untouched


def test_start_blocked_is_an_error_not_a_guess():
    s = room([obj("pallet_2", "pallet", 290, 300, 64, 44, label="P2")])       # pallet on top of the worker
    assert rules.reachable_exits(s, "W1") is None
    with pytest.raises(RuleError):
        rules.derive_answer(s, "reachability", {"mode": "bool", "worker": "W1", "exit": "A"})


def test_unknown_inputs_raise():
    with pytest.raises(RuleError):
        rules.derive_answer(room(), "relation", {"subtype": "nope"})
    with pytest.raises(RuleError):
        rules.derive_answer(room(), "telepathy", {})


# --------------------------------------------------------------------------- #
# Independent cross-checks: a second implementation must agree with rules.py
# --------------------------------------------------------------------------- #
def _raster_mask(shape, rect):
    return {(x, y) for x in range(rect[0], rect[2]) for y in range(rect[1], rect[3])}


def test_exit_obstruction_matches_pixel_raster():
    checked = 0
    for seed in range(40):
        s = generate_scene(seed, 3)
        for lab in "AB":
            cor = rules.exit_corridor(s, lab)
            cor_px = _raster_mask(None, cor)
            hit = any(cor_px & _raster_mask(None, o.bbox.rect()) for o in s.objects if o.kind in rules.EXIT_OBSTACLES)
            assert hit == rules.exit_obstructed(s, lab)
            checked += 1
    assert checked == 80


def test_zone_membership_matches_pixel_raster():
    for seed in range(60):
        s = generate_scene(seed, 2)
        zone = rules.rect_of(rules.zone_object(s))
        for w in s.of_kind("worker"):
            fx, fy = rules.worker_foot(w)
            assert (zone[0] <= fx <= zone[2] and zone[1] <= fy <= zone[3]) == rules.worker_in_zone(s, w)


def _cheb_dist(px, py, r):
    dx = max(r[0] - px, 0, px - r[2])
    dy = max(r[1] - py, 0, py - r[3])
    return max(dx, dy)


def _reference_reach(scene, worker_label, exit_label):
    """Union-find on grid cells; blocked-ness from point-to-rect Chebyshev distance (a different formulation)."""
    cols, rows = scene.width // GRID, scene.height // GRID
    obstacles = [o.bbox.rect() for o in scene.objects if o.kind in rules.ROUTE_OBSTACLES or o.kind == "zone"]

    keep = WALL + WORKER_RADIUS

    def free(i, j):
        cx, cy = (i + .5) * GRID, (j + .5) * GRID
        if cx < keep or cx > scene.width - keep or cy < keep or cy > scene.height - keep:
            return False
        return not any(_cheb_dist(cx, cy, r) <= WORKER_RADIUS for r in obstacles)

    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    cells = [(i, j) for j in range(rows) for i in range(cols) if free(i, j)]
    for c in cells:
        parent[c] = c
    for (i, j) in cells:
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            n = (i + di, j + dj)
            if n in parent and (di == 0 or dj == 0 or ((i + di, j) in parent and (i, j + dj) in parent)):
                parent[find((i, j))] = find(n)
    w = rules.worker_object(scene, worker_label)
    fx, fy = rules.worker_foot(w)
    start = (fx // GRID, (fy - 1) // GRID)
    if start not in parent:
        return None
    ex = rules.exit_object(scene, exit_label)
    strip = rules.door_strip_rect(ex.bbox.rect(), ex.attributes["wall"], scene.width, scene.height)
    goals = [(i, j) for (i, j) in cells if strip[0] <= (i + .5) * GRID <= strip[2] and strip[1] <= (j + .5) * GRID <= strip[3]]
    return any(find(g) == find(start) for g in goals)


def test_route_planner_matches_independent_union_find():
    compared = 0
    for seed in range(30):
        s = generate_scene(seed, 3)
        for w in s.of_kind("worker"):
            for lab in "AB":
                ref = _reference_reach(s, w.label, lab)
                got = rules.analyze_route(s, w.label, lab)
                if ref is None:
                    assert got.status == "start_blocked"
                else:
                    assert got.status == "ok" and got.reachable == ref, (seed, w.label, lab)
                compared += 1
    assert compared > 100


def test_geometry_edge_cases():
    a, b = (0, 0, 10, 10), (10, 0, 20, 10)
    assert not geo.intersects(a, b) and geo.gap(a, b) == 0
    assert geo.intersects(a, geo.inflate(b, 1))
    assert geo.is_empty(geo.inflate(a, -6)) and not geo.contains_point(geo.inflate(a, -6), 5, 5)
    assert math.isclose(geo.center(a)[0], 5)
