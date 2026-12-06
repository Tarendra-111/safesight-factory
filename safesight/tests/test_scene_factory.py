import pytest

from safesight import geometry as geo
from safesight import rules
from safesight.scene_factory import MUTATIONS, MutationNotApplicable, generate_scene, mutate_scene

PHYSICAL = ("worker", "forklift", "pallet", "cart", "spill", "sign")


def test_generation_is_deterministic_and_seed_sensitive():
    assert generate_scene(7, 2, "warehouse_safety") == generate_scene(7, 2, "warehouse_safety")
    assert generate_scene(7, 2).scene_id != generate_scene(8, 2).scene_id


def test_bad_arguments():
    with pytest.raises(ValueError):
        generate_scene(1, 9)
    with pytest.raises(ValueError):
        generate_scene(1, 1, "airport")


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4])
def test_scenes_are_structurally_valid(difficulty):
    for seed in range(40):
        s = generate_scene(seed, difficulty)
        ids = [o.object_id for o in s.objects]
        assert len(ids) == len(set(ids))
        assert len(s.of_kind("zone")) == 1 and rules.exit_labels(s) == ["A", "B"]
        for o in s.objects:
            b = o.bbox
            assert 0 <= b.x and 0 <= b.y and b.x2 <= s.width and b.y2 <= s.height
        # no unintended overlaps among physical objects (occluders are flagged on purpose)
        phys = [o for o in s.objects if o.kind in PHYSICAL]
        for i, a in enumerate(phys):
            for b in phys[i + 1:]:
                if geo.intersects(a.bbox.rect(), b.bbox.rect()):
                    assert a.attributes.get("occludes") or b.attributes.get("occludes"), (a.object_id, b.object_id)
        # labels are unique per kind
        for kind in ("worker", "pallet"):
            labels = [o.label for o in s.of_kind(kind)]
            assert len(labels) == len(set(labels))
        # clearance areas never overlap each other
        ca, cb = rules.exit_corridor(s, "A"), rules.exit_corridor(s, "B")
        assert not geo.intersects(ca, cb)
        assert s.relations == rules.compute_relations(s)


def test_difficulty_increases_complexity():
    sizes = {d: sum(len(generate_scene(s, d).objects) for s in range(30)) / 30 for d in (1, 4)}
    assert sizes[4] > sizes[1] + 5


def test_cross_boundary_flips_exactly_the_target_worker():
    done = 0
    for seed in range(60):
        s = generate_scene(seed, 2)
        w = s.of_kind("worker")[0]
        try:
            m = mutate_scene(s, "cross_exclusion_boundary", target=w.label)
        except MutationNotApplicable:
            continue
        before = rules.worker_in_zone(s, w)
        after = rules.worker_in_zone(m, m.by_label("worker", w.label))
        assert before != after
        diff = rules.facts_diff(rules.derive_facts(s), rules.derive_facts(m))
        assert all(k.startswith(("in_zone:", "violations", "reach:")) for k in diff)
        assert m.scene_id != s.scene_id and m.metadata["parent"] == s.scene_id
        done += 1
    assert done >= 30


def test_mutations_are_deterministic_and_leave_the_original_untouched():
    s = generate_scene(11, 2)
    snapshot = s.to_dict()
    a, b = mutate_scene(s, "recolor"), mutate_scene(s, "recolor")
    assert a == b and s.to_dict() == snapshot


def test_control_mutations_change_no_fact():
    for seed in range(25):
        s = generate_scene(seed, 3)
        for m in ("recolor", "shift_distractor"):
            try:
                v = mutate_scene(s, m)
            except MutationNotApplicable:
                continue
            assert rules.facts_diff(rules.derive_facts(s), rules.derive_facts(v)) == []


def test_block_and_clear_exit_and_stable_labels():
    s = next(generate_scene(i, 1) for i in range(60)
             if not any(rules.exit_obstructed(generate_scene(i, 1), x) for x in "AB"))
    blocked = mutate_scene(s, "block_exit", target="A")
    assert rules.exit_obstructed(blocked, "A") and not rules.exit_obstructed(s, "A")
    old = {o.object_id: o.label for o in s.of_kind("pallet")}
    assert all(blocked.get(i).label == lab for i, lab in old.items())          # no relabelling
    cleared = mutate_scene(blocked, "clear_exit", target="A")
    assert not rules.exit_obstructed(cleared, "A")
    with pytest.raises(MutationNotApplicable):
        mutate_scene(cleared, "clear_exit", target="A")


def test_toggle_ppe_and_unknown_mutation():
    s = generate_scene(5, 1)
    w = s.of_kind("worker")[0]
    t = mutate_scene(s, "toggle_helmet", target=w.label)
    assert t.by_label("worker", w.label).attributes["helmet"] != w.attributes["helmet"]
    with pytest.raises(ValueError):
        mutate_scene(s, "explode")
    assert set(MUTATIONS) >= {"toggle_vest", "remove_obstacle"}
