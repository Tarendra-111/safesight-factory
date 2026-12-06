"""Seeded scene-graph generator and copy-on-write counterfactual mutations.

Generation is *constructive*: intents (is a worker in the zone? is an exit blocked? is PPE
missing?) are sampled first, then the layout is built to realise them with clear pixel
margins. Everything is rejection-sampled with a local ``random.Random`` so a seed always
reproduces the same scene.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from . import geometry as geo
from . import rules
from .domain import (CANVAS_H, CANVAS_W, CART_H, CART_W, CORRIDOR_DEPTH, DEFAULT_MARGIN, DOOR_W,
                     FORKLIFT_LONG, FORKLIFT_SHORT, PALLET_LONG, PALLET_SHORT, RULE_SET_VERSION,
                     SIGN_SIZE, SPILL_H, SPILL_W, WALL, WORKER_H, WORKER_W, BoundingBox,
                     SceneObject, SceneSpec, derive_seed, scene_id_for)
from .geometry import Rect

DIFFICULTY: dict[int, dict[str, Any]] = {
    1: dict(workers=(1, 2), forklifts=(1, 1), pallets=(2, 3), carts=(0, 0), spills=(0, 0), signs=(0, 1),
            occlusion=0.0, structure=0.0, near=0.20, decoy=0.0),
    2: dict(workers=(2, 3), forklifts=(1, 2), pallets=(3, 4), carts=(0, 1), spills=(0, 1), signs=(1, 2),
            occlusion=0.30, structure=0.15, near=0.35, decoy=0.25),
    3: dict(workers=(2, 4), forklifts=(2, 2), pallets=(3, 5), carts=(1, 2), spills=(1, 1), signs=(2, 3),
            occlusion=0.50, structure=0.45, near=0.50, decoy=0.45),
    4: dict(workers=(3, 4), forklifts=(2, 3), pallets=(4, 5), carts=(2, 3), spills=(1, 2), signs=(3, 4),
            occlusion=0.70, structure=0.70, near=0.60, decoy=0.65),
}
HELMET_COLORS = ("yellow", "white", "blue")
VEST_COLORS = ("orange", "lime")
SHIRT_COLORS = ("slate", "maroon", "teal")
FORKLIFT_COLORS = ("yellow", "blue", "red")
SIGN_TEXTS = ("STOP", "SLOW", "!", "EXIT")
CLEARANCE_GAP = 16          # non-blocking objects keep this far from every exit clearance area


class SceneGenerationError(RuntimeError):
    """No valid layout was found within the attempt budget."""


class MutationNotApplicable(ValueError):
    """The requested mutation cannot be applied to this scene."""


@dataclass
class _Item:
    kind: str
    rect: Rect
    attrs: dict[str, Any] = field(default_factory=dict)


def _min_gap(a: str, b: str) -> int:
    kinds = {a, b}
    if "sign" in kinds:
        return 10
    if "worker" in kinds:
        return 28            # worker start must stay robustly free for route planning
    return 14


class _Layout:
    """Mutable working state for one generation attempt."""

    def __init__(self, rng: random.Random, params: dict[str, Any], difficulty: int):
        self.rng, self.p, self.difficulty = rng, params, difficulty
        self.items: list[_Item] = []
        self.corridors: dict[str, Rect] = {}
        self.zone: Rect | None = None
        self.structures: list[str] = []

    # ---- placement ------------------------------------------------------- #
    def fits(self, rect: Rect, kind: str, *, ignore: tuple[_Item, ...] = (), inside_zone: bool | None = False,
             in_corridor_of: str | None = None) -> bool:
        x0, y0, x1, y1 = rect
        side, top_pad, bottom = (12, 24, 24) if kind == "worker" else (8, 8, 8)   # workers: label tag + route start margin
        if x0 < WALL + side or x1 > CANVAS_W - WALL - side or y0 < WALL + top_pad or y1 > CANVAS_H - WALL - bottom:
            return False
        for it in self.items:
            if it in ignore:
                continue
            if geo.gap(rect, it.rect) < _min_gap(kind, it.kind):
                return False
        for lab, cor in self.corridors.items():
            if lab == in_corridor_of:
                continue
            if geo.gap(rect, cor) < CLEARANCE_GAP:
                return False
        if self.zone is not None and inside_zone is not None:
            if inside_zone:
                if not geo.contains_rect(geo.inflate(self.zone, -16), rect):
                    return False
            else:
                if geo.gap(rect, self.zone) < 24:
                    return False
        return True

    def place(self, kind: str, w: int, h: int, region: Rect, *, tries: int = 90, **kw: Any) -> Rect | None:
        rx0, ry0, rx1, ry1 = region
        if rx1 - rx0 < w or ry1 - ry0 < h:
            return None
        for _ in range(tries):
            x = self.rng.randint(rx0, rx1 - w)
            y = self.rng.randint(ry0, ry1 - h)
            rect = (x, y, x + w, y + h)
            if self.fits(rect, kind, **kw):
                return rect
        return None

    def add(self, kind: str, rect: Rect, **attrs: Any) -> _Item:
        item = _Item(kind, rect, dict(attrs))
        self.items.append(item)
        return item

    @property
    def interior(self) -> Rect:
        return (WALL + 8, WALL + 8, CANVAS_W - WALL - 8, CANVAS_H - WALL - 8)


def _door_rect(wall: str, offset: int) -> Rect:
    if wall == "top":
        return (offset, 0, offset + DOOR_W, WALL)
    if wall == "bottom":
        return (offset, CANVAS_H - WALL, offset + DOOR_W, CANVAS_H)
    if wall == "left":
        return (0, offset, WALL, offset + DOOR_W)
    return (CANVAS_W - WALL, offset, CANVAS_W, offset + DOOR_W)


def _pallet_size(rng: random.Random) -> tuple[int, int]:
    return (PALLET_LONG, PALLET_SHORT) if rng.random() < 0.5 else (PALLET_SHORT, PALLET_LONG)


def _forklift_size(heading: str) -> tuple[int, int]:
    return (FORKLIFT_LONG, FORKLIFT_SHORT) if heading in ("E", "W") else (FORKLIFT_SHORT, FORKLIFT_LONG)


# --------------------------------------------------------------------------- #
# One generation attempt
# --------------------------------------------------------------------------- #
def _attempt(rng: random.Random, difficulty: int) -> tuple[list[_Item], Rect, dict[str, Any]] | None:
    p = DIFFICULTY[difficulty]
    L = _Layout(rng, p, difficulty)
    meta: dict[str, Any] = {"intent": {}, "structures": [], "occlusion": []}

    # 1. exits A and B on walls, with disjoint clearance areas -------------------------------
    walls = ["top", "bottom", "left", "right"]
    wall_a = rng.choice(walls)
    wall_b = rng.choice([w for w in walls if w != wall_a]) if rng.random() < 0.85 else wall_a
    for label, wall in (("A", wall_a), ("B", wall_b)):
        span = (CANVAS_W if wall in ("top", "bottom") else CANVAS_H) - 2 * WALL - DOOR_W - 2 * 48
        for _ in range(40):
            off = WALL + 48 + rng.randint(0, span)
            door = _door_rect(wall, off)
            cor = rules.corridor_rect(door, wall, CANVAS_W, CANVAS_H)
            if all(geo.gap(cor, other) >= 40 for other in L.corridors.values()):
                L.corridors[label] = cor
                L.add("exit", door, label=label, wall=wall)
                break
        else:
            return None

    # 2. forklift exclusion zone ------------------------------------------------------------
    zw, zh = rng.randint(230, 320), rng.randint(160, 220)
    zone_rect = None
    for _ in range(80):
        x = rng.randint(WALL + 24, CANVAS_W - WALL - 24 - zw)
        y = rng.randint(WALL + 24, CANVAS_H - WALL - 24 - zh)
        cand = (x, y, x + zw, y + zh)
        if all(geo.gap(cand, cor) >= 24 for cor in L.corridors.values()):
            zone_rect = cand
            break
    if zone_rect is None:
        return None
    L.zone = zone_rect

    # 3. exit blockers (placed first so everything else avoids them) --------------------------
    blocked_intent = {lab: rng.random() < 0.40 for lab in ("A", "B")}
    meta["intent"]["blocked"] = dict(blocked_intent)
    for lab, want in blocked_intent.items():
        if not want:
            continue
        cor = L.corridors[lab]
        ccx, ccy = geo.center(cor)
        kind = rng.choices(["pallet", "cart", "spill"], weights=[6, 2, 2])[0]
        w, h = {"pallet": _pallet_size(rng), "cart": (CART_W, CART_H), "spill": (SPILL_W, SPILL_H)}[kind]
        placed = None
        for _ in range(30):
            x = int(ccx - w / 2 + rng.randint(-8, 8))
            y = int(ccy - h / 2 + rng.randint(-14, 14))
            rect = (x, y, x + w, y + h)
            if geo.contains_rect(cor, rect) and L.fits(rect, kind, inside_zone=None, in_corridor_of=lab):
                placed = rect
                break
        if placed is None:
            return None
        L.add(kind, placed, blocker=lab)

    # 4. optional structures: boxed-in worker ("pen") and pallet barrier row ---------------------
    pen_worker_rect: Rect | None = None
    if difficulty >= 2 and rng.random() < p["structure"]:
        r = _place_pen(L, rng, meta)
        if r is None:
            return None
        pen_worker_rect = r
    if difficulty >= 3 and rng.random() < p["structure"]:
        if not _place_barrier(L, rng, meta):
            return None

    # 5. forklifts ----------------------------------------------------------------------------
    n_forklifts = rng.randint(*p["forklifts"])
    for k in range(n_forklifts):
        heading = rng.choice("NESW")
        w, h = _forklift_size(heading)
        inside = (k == 0 and rng.random() < 0.55) or (k > 0 and rng.random() < 0.30)
        region = geo.inflate(zone_rect, -16) if inside else L.interior
        rect = L.place("forklift", w, h, region, inside_zone=inside)
        if rect is None:
            return None
        L.add("forklift", rect, heading=heading, color=rng.choice(FORKLIFT_COLORS))
    meta["intent"]["forklift_in_zone"] = any(
        geo.contains_rect(geo.inflate(zone_rect, -16), it.rect) for it in L.items if it.kind == "forklift")

    # 6. workers ------------------------------------------------------------------------------
    n_workers = rng.randint(*p["workers"])
    breach = rng.random() < 0.5
    ppe_violation = rng.random() < 0.5
    meta["intent"]["worker_in_zone"] = breach
    meta["intent"]["ppe_violation"] = ppe_violation
    in_zone_idx = rng.randrange(n_workers) if breach else -1
    bad_idx = rng.randrange(n_workers) if ppe_violation else -1
    pen_idx = rng.choice([i for i in range(n_workers) if i != in_zone_idx]) if pen_worker_rect and n_workers > 1 else -1
    if pen_worker_rect and pen_idx < 0:
        return None
    for k in range(n_workers):
        if k == pen_idx:
            rect = pen_worker_rect
        elif k == in_zone_idx:
            rect = L.place("worker", WORKER_W, WORKER_H, geo.inflate(zone_rect, -16), inside_zone=True)
        elif rng.random() < p["near"]:
            rect = _place_near_zone(L, rng)
            if rect is None:
                rect = L.place("worker", WORKER_W, WORKER_H, L.interior, inside_zone=False)
        else:
            rect = L.place("worker", WORKER_W, WORKER_H, L.interior, inside_zone=False)
        if rect is None:
            return None
        helmet, vest = True, True
        if k == bad_idx:
            kind_of_violation = rng.choice(["helmet", "vest", "both"])
            helmet = kind_of_violation == "vest"
            vest = kind_of_violation == "helmet"
        L.add("worker", rect, helmet=helmet, vest=vest,
              helmet_color=rng.choice(HELMET_COLORS) if helmet else "none",
              vest_color=rng.choice(VEST_COLORS) if vest else "none",
              shirt_color=rng.choice(SHIRT_COLORS))

    # 7. scatter pallets, carts, spills, signs -----------------------------------------------------
    for _ in range(rng.randint(*p["pallets"])):
        w, h = _pallet_size(rng)
        inside = rng.random() < 0.18
        region = geo.inflate(zone_rect, -16) if inside else L.interior
        rect = L.place("pallet", w, h, region, inside_zone=inside)
        if rect is None:
            return None
        L.add("pallet", rect)
    for _ in range(rng.randint(*p["carts"])):
        rect = L.place("cart", CART_W, CART_H, L.interior, inside_zone=False)
        if rect is None:
            return None
        L.add("cart", rect, color=rng.choice(["gray", "steel"]))
    for _ in range(rng.randint(*p["spills"])):
        rect = L.place("spill", SPILL_W, SPILL_H, L.interior, inside_zone=False)
        if rect is None:
            return None
        L.add("spill", rect)
    for _ in range(rng.randint(*p["signs"])):
        rect = L.place("sign", SIGN_SIZE, SIGN_SIZE, L.interior, inside_zone=None)
        if rect is None:
            return None
        text = "EXIT" if rng.random() < p["decoy"] else rng.choice(["STOP", "SLOW", "!"])
        L.add("sign", rect, text=text)

    # 8. near-miss clearance distractor: a pallet just outside an unblocked exit's clearance area ----------
    if difficulty >= 2:
        for lab, want in blocked_intent.items():
            if want or rng.random() > p["near"]:
                continue
            cor = L.corridors[lab]
            w, h = _pallet_size(rng)
            side = rng.choice(["l", "r"]) if cor[2] - cor[0] < cor[3] - cor[1] else rng.choice(["u", "d"])
            g = rng.randint(CLEARANCE_GAP + 2, CLEARANCE_GAP + 24)
            if side == "l":
                rect = (cor[0] - g - w, cor[1] + 10, cor[0] - g, cor[1] + 10 + h)
            elif side == "r":
                rect = (cor[2] + g, cor[1] + 10, cor[2] + g + w, cor[1] + 10 + h)
            elif side == "u":
                rect = (cor[0] + 10, cor[1] - g - h, cor[0] + 10 + w, cor[1] - g)
            else:
                rect = (cor[0] + 10, cor[3] + g, cor[0] + 10 + w, cor[3] + g + h)
            if L.fits(rect, "pallet", inside_zone=False) and geo.gap(rect, cor) >= CLEARANCE_GAP:
                L.add("pallet", rect, near_miss=lab)

    # 9. occlusion distractor: a pallet in front of a worker's legs ------------------------------
    if rng.random() < p["occlusion"]:
        victims = [it for it in L.items if it.kind == "worker"]
        rng.shuffle(victims)
        for v in victims:
            x0, y0, _x1, _y1 = v.rect
            px = x0 + rng.randint(-(PALLET_LONG - 14), WORKER_W - 14)
            py = y0 + 46 + rng.randint(0, 3)
            rect = (px, py, px + PALLET_LONG, py + PALLET_SHORT)
            if L.fits(rect, "pallet", ignore=(v,), inside_zone=None):
                L.add("pallet", rect, occludes=True)
                meta["occlusion"].append("legs")
                break

    meta["structures"] = list(L.structures)
    return L.items, zone_rect, meta


def _place_near_zone(L: _Layout, rng: random.Random) -> Rect | None:
    """A near-miss worker: just outside the zone border (clear gap of 24-64 px)."""
    zx0, zy0, zx1, zy1 = L.zone  # type: ignore[misc]
    for _ in range(40):
        g = rng.randint(24, 64)
        side = rng.choice("lrud")
        if side in "lr":
            y = rng.randint(zy0 - 10, zy1 - WORKER_H + 10)
            x = zx0 - g - WORKER_W if side == "l" else zx1 + g
        else:
            x = rng.randint(zx0 - 10, zx1 - WORKER_W + 10)
            y = zy0 - g - WORKER_H if side == "u" else zy1 + g
        rect = (x, y, x + WORKER_W, y + WORKER_H)
        if L.fits(rect, "worker", inside_zone=False):
            return rect
    return None


def _place_pen(L: _Layout, rng: random.Random, meta: dict[str, Any]) -> Rect | None:
    """Pallets boxed around a worker; closed pens make every exit unreachable."""
    ix, iy, thick = 52, 64, PALLET_SHORT           # inner half-sizes, pallet thickness
    outer_w, outer_h = 2 * (ix + thick), 2 * (iy + thick)
    region = L.interior
    for _ in range(60):
        cx = rng.randint(region[0] + outer_w // 2, region[2] - outer_w // 2)
        cy = rng.randint(region[1] + outer_h // 2 + 16, region[3] - outer_h // 2)
        outer = (cx - ix - thick, cy - iy - thick, cx + ix + thick, cy + iy + thick)
        segs: list[tuple[str, Rect]] = []
        for k in range(3):
            segs.append((f"t{k}", (cx - ix - thick + PALLET_LONG * k, cy - iy - thick,
                                   cx - ix - thick + PALLET_LONG * (k + 1), cy - iy)))
            segs.append((f"b{k}", (cx - ix - thick + PALLET_LONG * k, cy + iy,
                                   cx - ix - thick + PALLET_LONG * (k + 1), cy + iy + thick)))
        for k in range(2):
            segs.append((f"l{k}", (cx - ix - thick, cy - iy + PALLET_LONG * k, cx - ix, cy - iy + PALLET_LONG * (k + 1))))
            segs.append((f"r{k}", (cx + ix, cy - iy + PALLET_LONG * k, cx + ix + thick, cy - iy + PALLET_LONG * (k + 1))))
        ok = L.fits(outer, "pallet", inside_zone=False)
        if not ok:
            continue
        gap_name = rng.choice(["t1", "b1", "l0", "l1", "r0", "r1"]) if rng.random() < 0.5 else None
        for name, rect in segs:
            if name != gap_name:
                L.add("pallet", rect, structure="pen")
        L.structures.append("pen_open" if gap_name else "pen_closed")
        meta["structures"].append("pen_open" if gap_name else "pen_closed")
        return (cx - WORKER_W // 2, cy - WORKER_H // 2, cx + WORKER_W // 2, cy + WORKER_H // 2)
    return None


def _place_barrier(L: _Layout, rng: random.Random, meta: dict[str, Any]) -> bool:
    """A straight row of touching pallets, optionally with one wide opening."""
    horizontal = rng.random() < 0.5
    n = rng.randint(3, 5)
    pw, ph = (PALLET_LONG, PALLET_SHORT) if horizontal else (PALLET_SHORT, PALLET_LONG)
    length = n * (PALLET_LONG)
    region = L.interior
    for _ in range(60):
        if horizontal:
            x = rng.randint(region[0], region[2] - length)
            y = rng.randint(region[1] + 16, region[3] - ph)
            rects = [(x + PALLET_LONG * k, y, x + PALLET_LONG * (k + 1), y + ph) for k in range(n)]
        else:
            x = rng.randint(region[0], region[2] - pw)
            y = rng.randint(region[1] + 16, region[3] - length)
            rects = [(x, y + PALLET_LONG * k, x + pw, y + PALLET_LONG * (k + 1)) for k in range(n)]
        outer = (min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects))
        if not L.fits(outer, "pallet", inside_zone=False):
            continue
        skip = rng.randrange(1, n - 1) if rng.random() < 0.5 else -1
        for k, r in enumerate(rects):
            if k != skip:
                L.add("pallet", r, structure="barrier")
        tag = "barrier_open" if skip >= 0 else "barrier_closed"
        L.structures.append(tag)
        meta["structures"].append(tag)
        return True
    return False


# --------------------------------------------------------------------------- #
# Assembly: ids, labels, z-order
# --------------------------------------------------------------------------- #
def _z_index(kind: str, rect: Rect) -> int:
    if kind in ("zone", "exit"):
        return 0
    if kind == "spill":
        return 1
    if kind == "sign":
        return 2
    return 10 + rect[3]          # painter's order: lower on screen = closer to camera


def _assemble(items: list[_Item], zone_rect: Rect, seed: int, difficulty: int, meta: dict[str, Any],
              margin: int, extra_meta: dict[str, Any] | None = None) -> SceneSpec:
    objs: list[SceneObject] = []
    counters: dict[str, int] = {}

    def make(kind: str, rect: Rect, attrs: dict[str, Any]) -> None:
        counters[kind] = counters.get(kind, 0) + 1
        n = counters[kind]
        oid = f"{kind}_{attrs['label']}" if kind == "exit" else f"{kind}_{n}"
        objs.append(SceneObject(oid, kind, BoundingBox.from_rect(rect), attrs, _z_index(kind, rect)))

    def reading_order(it: _Item) -> tuple[int, int]:
        return (it.rect[1], it.rect[0])

    for it in sorted([i for i in items if i.kind == "exit"], key=lambda i: i.attrs["label"]):
        make("exit", it.rect, dict(it.attrs))
    make("zone", zone_rect, {"zone_type": "forklift_exclusion", "label": "Z"})
    for kind, prefix in (("worker", "W"), ("pallet", "P")):
        for n, it in enumerate(sorted([i for i in items if i.kind == kind], key=reading_order), start=1):
            attrs = dict(it.attrs)
            attrs["label"] = f"{prefix}{n}"
            make(kind, it.rect, attrs)
    for kind in ("forklift", "cart", "spill", "sign"):
        for it in sorted([i for i in items if i.kind == kind], key=reading_order):
            make(kind, it.rect, dict(it.attrs))

    metadata = dict(meta)
    metadata.update({"difficulty": difficulty, "profile": "warehouse_safety", "margin_px": margin})
    if extra_meta:
        metadata.update(extra_meta)
    sid = scene_id_for(objs, CANVAS_W, CANVAS_H)
    scene = SceneSpec(sid, seed, CANVAS_W, CANVAS_H, tuple(objs), (), RULE_SET_VERSION, metadata)
    return _with_relations(scene)


def _with_relations(scene: SceneSpec) -> SceneSpec:
    return scene.with_objects(scene.objects, relations=rules.compute_relations(scene))


def generate_scene(seed: int, difficulty: int, profile: str = "warehouse_safety", *,
                   margin: int = DEFAULT_MARGIN, max_attempts: int = 60) -> SceneSpec:
    """Deterministically generate a warehouse-safety scene graph."""
    if profile != "warehouse_safety":
        raise ValueError(f"unknown profile {profile!r}")
    if difficulty not in DIFFICULTY:
        raise ValueError(f"difficulty must be one of {sorted(DIFFICULTY)}")
    rng = random.Random(derive_seed("scene", seed, difficulty, profile))
    for _ in range(max_attempts):
        result = _attempt(rng, difficulty)
        if result is not None:
            items, zone_rect, meta = result
            return _assemble(items, zone_rect, seed, difficulty, meta, margin)
    raise SceneGenerationError(f"no valid scene for seed={seed} difficulty={difficulty}")


# --------------------------------------------------------------------------- #
# Counterfactual mutations (copy-on-write; every mutation is deterministic)
# --------------------------------------------------------------------------- #
MUTATIONS = ("cross_exclusion_boundary", "toggle_helmet", "toggle_vest", "block_exit", "clear_exit",
             "remove_obstacle", "recolor", "shift_distractor")
_PHYSICAL = ("worker", "forklift", "pallet", "cart", "spill", "sign")


def _fits_rect(scene: SceneSpec, rect: Rect, kind: str, ignore: set[str], inside_zone: bool | None,
               in_corridor_of: str | None = None) -> bool:
    x0, y0, x1, y1 = rect
    side, top_pad, bottom = (12, 24, 24) if kind == "worker" else (8, 8, 8)
    if x0 < WALL + side or x1 > scene.width - WALL - side or y0 < WALL + top_pad or y1 > scene.height - WALL - bottom:
        return False
    for o in scene.objects:
        if o.kind in _PHYSICAL and o.object_id not in ignore:
            if geo.gap(rect, o.bbox.rect()) < _min_gap(kind, o.kind):
                return False
    for lab in rules.exit_labels(scene):
        if lab != in_corridor_of and geo.gap(rect, rules.exit_corridor(scene, lab)) < CLEARANCE_GAP:
            return False
    if inside_zone is not None:
        zone = rules.rect_of(rules.zone_object(scene))
        if inside_zone:
            if not geo.contains_rect(geo.inflate(zone, -16), rect):
                return False
        elif geo.gap(rect, zone) < 24:
            return False
    return True


def _replace(scene: SceneSpec, object_id: str, *, rect: Rect | None = None, attrs: dict[str, Any] | None = None) -> list[SceneObject]:
    out = []
    for o in scene.objects:
        if o.object_id == object_id:
            bbox = BoundingBox.from_rect(rect) if rect is not None else o.bbox
            z = _z_index(o.kind, bbox.rect()) if rect is not None else o.z_index
            o = SceneObject(o.object_id, o.kind, bbox, attrs if attrs is not None else dict(o.attributes), z)
        out.append(o)
    return out


def _pick(scene: SceneSpec, kind: str, rng: random.Random, target: str | None) -> SceneObject:
    pool = scene.of_kind(kind)
    if target is not None:
        pool = [o for o in pool if o.label == target]
    if not pool:
        raise MutationNotApplicable(f"no {kind} available (target={target!r})")
    return rng.choice(sorted(pool, key=lambda o: o.object_id))


def _mut_cross_boundary(scene: SceneSpec, rng: random.Random, target: str | None) -> tuple[list[SceneObject], dict[str, Any]]:
    w = _pick(scene, "worker", rng, target)
    zone = rules.rect_of(rules.zone_object(scene))
    was_inside = rules.worker_in_zone(scene, w)
    x0, y0, _x1, _y1 = w.bbox.rect()
    ignore = {w.object_id}
    cands: list[Rect] = []
    if not was_inside:
        inner = geo.inflate(zone, -16)
        cx = min(max(x0, inner[0]), inner[2] - WORKER_W)
        cy = min(max(y0, inner[1]), inner[3] - WORKER_H)
        cands.append((cx, cy, cx + WORKER_W, cy + WORKER_H))
        for _ in range(80):
            x, y = rng.randint(inner[0], inner[2] - WORKER_W), rng.randint(inner[1], inner[3] - WORKER_H)
            cands.append((x, y, x + WORKER_W, y + WORKER_H))
    else:
        for g in (28, 40, 56):
            cands += [(zone[0] - g - WORKER_W, y0, zone[0] - g, y0 + WORKER_H),
                      (zone[2] + g, y0, zone[2] + g + WORKER_W, y0 + WORKER_H),
                      (x0, zone[1] - g - WORKER_H, x0 + WORKER_W, zone[1] - g),
                      (x0, zone[3] + g, x0 + WORKER_W, zone[3] + g + WORKER_H)]
        for _ in range(80):
            x, y = rng.randint(WALL + 8, scene.width - WALL - 8 - WORKER_W), rng.randint(WALL + 24, scene.height - WALL - 8 - WORKER_H)
            cands.append((x, y, x + WORKER_W, y + WORKER_H))
    cands = [c for c in cands if c != w.bbox.rect()]
    cands.sort(key=lambda c: abs(c[0] - x0) + abs(c[1] - y0))
    for c in cands:
        if _fits_rect(scene, c, "worker", ignore, inside_zone=not was_inside):
            return _replace(scene, w.object_id, rect=c), {"target": w.label, "to": "outside" if was_inside else "inside"}
    raise MutationNotApplicable("no free position across the zone boundary")


def _mut_toggle(attr: str):
    def fn(scene: SceneSpec, rng: random.Random, target: str | None) -> tuple[list[SceneObject], dict[str, Any]]:
        w = _pick(scene, "worker", rng, target)
        attrs = dict(w.attributes)
        now = not bool(attrs.get(attr, False))
        attrs[attr] = now
        color_key = "helmet_color" if attr == "helmet" else "vest_color"
        palette = HELMET_COLORS if attr == "helmet" else VEST_COLORS
        attrs[color_key] = rng.choice(palette) if now else "none"
        return _replace(scene, w.object_id, attrs=attrs), {"target": w.label, "now": now}
    return fn


def _next_pallet_label(scene: SceneSpec) -> tuple[str, str]:
    nums = [int(o.label[1:]) for o in scene.of_kind("pallet") if o.label[1:].isdigit()]
    n = (max(nums) if nums else 0) + 1
    return f"P{n}", f"pallet_{n}"


def _mut_block_exit(scene: SceneSpec, rng: random.Random, target: str | None) -> tuple[list[SceneObject], dict[str, Any]]:
    labels = [lab for lab in rules.exit_labels(scene) if not rules.exit_obstructed(scene, lab)]
    if target is not None:
        labels = [lab for lab in labels if lab == target]
    if not labels:
        raise MutationNotApplicable("no unobstructed exit to block")
    lab = rng.choice(labels)
    cor = rules.exit_corridor(scene, lab)
    ccx, ccy = geo.center(cor)
    for _ in range(60):
        w, h = _pallet_size(rng)
        x, y = int(ccx - w / 2 + rng.randint(-8, 8)), int(ccy - h / 2 + rng.randint(-14, 14))
        rect = (x, y, x + w, y + h)
        if geo.contains_rect(cor, rect) and _fits_rect(scene, rect, "pallet", set(), None, in_corridor_of=lab):
            label, oid = _next_pallet_label(scene)
            new = SceneObject(oid, "pallet", BoundingBox.from_rect(rect), {"label": label, "blocker": lab},
                              _z_index("pallet", rect))
            return list(scene.objects) + [new], {"target": lab, "added": label}
    raise MutationNotApplicable("no room to block the exit")


def _mut_clear_exit(scene: SceneSpec, rng: random.Random, target: str | None) -> tuple[list[SceneObject], dict[str, Any]]:
    labels = [lab for lab in rules.exit_labels(scene) if rules.exit_obstructed(scene, lab)]
    if target is not None:
        labels = [lab for lab in labels if lab == target]
    if not labels:
        raise MutationNotApplicable("no obstructed exit to clear")
    lab = rng.choice(labels)
    gone = set(rules.obstacles_in_corridor(scene, lab))
    return [o for o in scene.objects if o.object_id not in gone], {"target": lab, "removed": sorted(gone)}


def _mut_remove_obstacle(scene: SceneSpec, rng: random.Random, target: str | None) -> tuple[list[SceneObject], dict[str, Any]]:
    p = _pick(scene, "pallet", rng, target)
    return [o for o in scene.objects if o.object_id != p.object_id], {"target": p.label}


def _mut_recolor(scene: SceneSpec, rng: random.Random, target: str | None) -> tuple[list[SceneObject], dict[str, Any]]:
    out, changed = [], 0
    for o in scene.objects:
        attrs = dict(o.attributes)
        if o.kind == "worker":
            attrs["shirt_color"] = rng.choice([c for c in SHIRT_COLORS if c != attrs.get("shirt_color")])
            if attrs.get("helmet"):
                attrs["helmet_color"] = rng.choice([c for c in HELMET_COLORS if c != attrs.get("helmet_color")])
            if attrs.get("vest"):
                attrs["vest_color"] = rng.choice([c for c in VEST_COLORS if c != attrs.get("vest_color")])
            changed += 1
        elif o.kind == "forklift":
            attrs["color"] = rng.choice([c for c in FORKLIFT_COLORS if c != attrs.get("color")])
            changed += 1
        out.append(SceneObject(o.object_id, o.kind, o.bbox, attrs, o.z_index))
    if not changed:
        raise MutationNotApplicable("nothing to recolor")
    return out, {"changed": changed}


def _mut_shift_distractor(scene: SceneSpec, rng: random.Random, target: str | None) -> tuple[list[SceneObject], dict[str, Any]]:
    signs = scene.of_kind("sign")
    if not signs:
        raise MutationNotApplicable("no sign to move")
    s = rng.choice(sorted(signs, key=lambda o: o.object_id))
    for _ in range(80):
        x = rng.randint(WALL + 8, scene.width - WALL - 8 - SIGN_SIZE)
        y = rng.randint(WALL + 8, scene.height - WALL - 8 - SIGN_SIZE)
        rect = (x, y, x + SIGN_SIZE, y + SIGN_SIZE)
        old = s.bbox.rect()
        if abs(x - old[0]) + abs(y - old[1]) >= 60 and _fits_rect(scene, rect, "sign", {s.object_id}, None):
            return _replace(scene, s.object_id, rect=rect), {"target": s.object_id}
    raise MutationNotApplicable("no free spot for the sign")


_MUTATION_FNS = {
    "cross_exclusion_boundary": _mut_cross_boundary,
    "toggle_helmet": _mut_toggle("helmet"),
    "toggle_vest": _mut_toggle("vest"),
    "block_exit": _mut_block_exit,
    "clear_exit": _mut_clear_exit,
    "remove_obstacle": _mut_remove_obstacle,
    "recolor": _mut_recolor,
    "shift_distractor": _mut_shift_distractor,
}


def mutate_scene(scene: SceneSpec, mutation: str, *, target: str | None = None,
                 margin: int = DEFAULT_MARGIN) -> SceneSpec:
    """Return a copy of ``scene`` with one controlled change (deterministic for a given scene)."""
    fn = _MUTATION_FNS.get(mutation)
    if fn is None:
        raise ValueError(f"unknown mutation {mutation!r}; choose from {MUTATIONS}")
    rng = random.Random(derive_seed("mutate", scene.scene_id, mutation, target or ""))
    objs, info = fn(scene, rng, target)
    meta = dict(scene.metadata)
    meta.update({"mutation": mutation, "parent": scene.scene_id, "mutation_info": info, "margin_px": margin})
    new = SceneSpec(scene_id_for(objs, scene.width, scene.height), scene.seed, scene.width, scene.height,
                    tuple(objs), (), scene.rule_set_version, meta)
    return _with_relations(new)
