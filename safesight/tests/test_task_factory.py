import random
import re

import pytest

from conftest import obj, room
from safesight import renderer, rules
from safesight import task_factory as tf
from safesight.domain import CAPABILITIES
from safesight.scene_factory import generate_scene


def scenes(n=15, d=2):
    return [generate_scene(i, d) for i in range(n)]


def test_every_capability_builds_somewhere_and_answers_match_rules():
    built = {c: 0 for c in CAPABILITIES}
    for s in scenes(30, 2):
        vis = renderer.visibility(s)
        for cap in CAPABILITIES:
            for c in tf.enumerate_candidates(s, cap, vis)[:2]:
                t = tf.build_task(s, cap, 5, params=c.params, vis=vis)
                assert t.reference_answer == rules.derive_answer(s, cap, c.params, vis=vis)
                built[cap] += 1
    assert all(n > 0 for n in built.values()), built


def test_questions_contain_no_internals():
    for s in scenes(12, 3):
        vis = renderer.visibility(s)
        for cap in CAPABILITIES:
            for c in tf.enumerate_candidates(s, cap, vis)[:2]:
                q = tf.build_task(s, cap, 1, params=c.params, vis=vis).question
                assert not any(o.object_id in q for o in s.objects)
                assert not re.search(r"\b\d{3,}\b", q)


def test_all_templates_render_for_all_params():
    s = room([obj("pallet_2", "pallet", 400, 480, 64, 44, label="P2"), obj("worker_2", "worker", 400, 400, 32, 56, label="W2", helmet=True, vest=True)])
    samples = [("count_visible", {"kind": "pallet"}), ("attribute", {"worker": "W1", "attr": "vest"}),
               ("relation", {"subtype": "worker_in_zone", "worker": "W1"}), ("relation", {"subtype": "any_forklift_in_zone"}),
               ("relation", {"subtype": "pallet_in_corridor", "pallet": "P2", "exit": "A"}), ("relation", {"subtype": "exit_obstructed", "exit": "B"}),
               ("comparison", {"mode": "clear"}), ("comparison", {"mode": "blocked"}), ("hazard_rule", {}),
               ("reachability", {"mode": "bool", "worker": "W1", "exit": "A"}), ("reachability", {"mode": "label", "worker": "W1"}),
               ("counterfactual", {"variant": "route", "worker": "W1", "exit": "A", "remove": "P2"}),
               ("counterfactual", {"variant": "exit", "exit": "A", "remove": "P2"}), ("counterfactual", {"variant": "ppe", "worker": "W1"})]
    for cap, params in samples:
        texts = {tid: tf.render_question(cap, params, tid) for tid in "abc"}
        assert len(set(texts.values())) == 3 and all(len(t) > 40 for t in texts.values())


def test_template_split_controls_phrasing():
    s = generate_scene(3, 2)
    vis = renderer.visibility(s)
    c = tf.enumerate_candidates(s, "count_visible", vis)[0]
    ids = {tf.build_task(s, "count_visible", seed, params=c.params, vis=vis, split="train").template_id for seed in range(30)}
    assert ids == {"a", "b"}
    held = tf.build_task(s, "count_visible", 1, params=c.params, vis=vis, split="heldout")
    assert held.template_id == "c" and held.heldout


def test_no_candidate_raises():
    boxed = room([obj("pallet_5", "pallet", 290, 300, 64, 44, label="P5")])      # worker's start is blocked
    with pytest.raises(tf.TaskNotApplicable):
        tf.build_task(boxed, "reachability", 1)


def test_ladders_have_probes_on_the_same_scene_and_correct_layers():
    found = 0
    for s in scenes(40, 1):
        for comp in ("hazard_rule", "reachability", "counterfactual"):
            ladder = tf.build_ladder(s, comp, 3, max_probes=4)
            if not ladder:
                continue
            head, probes = ladder[0], ladder[1:]
            assert head.role == "composite" and head.probe_ids == tuple(p.task_id for p in probes)
            assert all(p.scene_id == head.scene_id and p.role == "probe" and p.layer in ("perception", "spatial", "reasoning") for p in probes)
            found += 1
    assert found > 20


def test_balancer_prefers_the_rarer_answer():
    b = tf.Balancer()
    for _ in range(5):
        b.record("attribute", {"worker": "W1", "attr": "both"}, True)
    cands = [tf.Candidate("attribute", {"attr": "both"}, True), tf.Candidate("attribute", {"attr": "vest"}, False)]
    assert b.pick(cands, random.Random(0)).answer is False


def test_pair_plans_and_locality_rules():
    s = generate_scene(4, 2)
    vis = renderer.visibility(s)
    plans = tf.pair_plans(s, "relation", random.Random(1), False, vis)
    assert all(p.mutation == "cross_exclusion_boundary" and p.expect == "flip" for p in plans)
    controls = tf.pair_plans(s, "attribute", random.Random(1), True, vis)
    assert {p.mutation for p in controls} <= {"recolor", "shift_distractor"}
    assert tf.locality_ok("recolor", None, []) and not tf.locality_ok("recolor", None, ["in_zone:W1"])
    assert tf.locality_ok("toggle_vest", "W1", ["ppe:W1:vest", "violations"])
    assert not tf.locality_ok("toggle_vest", "W1", ["ppe:W2:vest"])
    assert not tf.locality_ok("cross_exclusion_boundary", "W1", ["in_zone:W2"])
