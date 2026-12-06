from dataclasses import replace

from conftest import make_scene, obj, room
from safesight import renderer, rules
from safesight import task_factory as tf
from safesight import validator as val
from safesight.domain import TaskSpec


def task_for(scene, cap, params, **kw):
    return tf.build_task(scene, cap, 1, params=params, vis=renderer.visibility(scene), **kw)


def codes(scene, task, **kw):
    return set(val.validate_task(scene, task, **kw).errors)


def test_clean_task_passes_every_check():
    s = room([obj("worker_2", "worker", 600, 300, 32, 56, label="W2", helmet=True, vest=True)])
    t = task_for(s, "relation", {"subtype": "worker_in_zone", "worker": "W2"})
    r = val.validate_task(s, t)
    assert r.valid and all(r.checks.values()) and set(r.checks) == set(val.CHECK_NAMES)


def test_occluded_evidence_is_rejected():
    s = room([obj("pallet_9", "pallet", 280, 330, 64, 44, label="P9")])           # covers W1's torso
    t = task_for(s, "attribute", {"worker": "W1", "attr": "both"})
    r = val.validate_task(s, t)
    assert not r.valid and "evidence_not_visible" in r.errors and not r.checks["visibility"]


def test_partially_hidden_legs_still_fine_for_attributes_but_not_for_zone_questions():
    s = room([obj("pallet_9", "pallet", 280, 346, 64, 44, label="P9")])           # legs only
    assert val.validate_task(s, task_for(s, "attribute", {"worker": "W1", "attr": "helmet"})).valid
    zone_q = task_for(s, "relation", {"subtype": "worker_in_zone", "worker": "W1"})
    assert "evidence_not_visible" in codes(s, zone_q)


def test_low_margin_layouts_are_rejected():
    edge = room([obj("worker_2", "worker", 600, 330, 32, 56, label="W2", helmet=True, vest=True)])   # feet 4 px inside the zone
    t = task_for(edge, "relation", {"subtype": "worker_in_zone", "worker": "W2"})
    assert "low_margin" in codes(edge, t)
    cor = rules.exit_corridor(room(), "A")
    near = room([obj("pallet_1", "pallet", cor[2] + 4, 60, 64, 44, label="P1")])
    assert "low_margin" in codes(near, task_for(near, "relation", {"subtype": "exit_obstructed", "exit": "A"}))


def test_straddling_the_zone_border_is_ambiguous():
    s = room([obj("worker_2", "worker", 500, 300, 32, 56, label="W2", helmet=True, vest=True)])   # half in, half out
    t = task_for(s, "relation", {"subtype": "worker_in_zone", "worker": "W2"})
    assert "ambiguous_straddle" in codes(s, t)


def test_tampered_reference_answer_is_caught():
    s = room()
    t = task_for(s, "attribute", {"worker": "W1", "attr": "both"})
    assert "answer_mismatch" in codes(s, replace(t, reference_answer=False))


def test_leakage_is_caught():
    s = room()
    t = task_for(s, "attribute", {"worker": "W1", "attr": "both"})
    assert "leakage" in codes(s, replace(t, question=t.question + " (object worker_1 at 300, 300)"))
    assert "leakage" in codes(s, replace(t, question=t.question + " It sits at 1024 pixels."))
    assert "leakage" in codes(s, replace(t, question=t.question + " The evidence is hidden."))


def test_label_uniqueness_and_missing_labels():
    dup = room([obj("worker_2", "worker", 400, 450, 32, 56, label="W1", helmet=True, vest=True)])
    t = task_for(room(), "attribute", {"worker": "W1", "attr": "both"})
    t = replace(t, scene_id=dup.scene_id)
    assert "label_not_unique" in codes(dup, t)


def test_schema_errors():
    s = room()
    t = task_for(s, "attribute", {"worker": "W1", "attr": "both"})
    assert "schema_invalid" in codes(s, replace(t, answer_type="integer"))
    assert "schema_invalid" in codes(s, replace(t, scene_id="sc-other"))
    assert "schema_invalid" in codes(s, replace(t, difficulty=7))
    assert "schema_invalid" in codes(s, replace(t, evidence_object_ids=("ghost",)))
    assert "schema_invalid" in codes(s, replace(t, reference_answer="yes"))
    assert "evidence_mismatch" in codes(s, replace(t, evidence_object_ids=("worker_1", "zone_1")))


def test_integrity_detects_a_tampered_image(tmp_path):
    s = room()
    art = renderer.render_scene(s, tmp_path / "s.svg")
    t = task_for(s, "attribute", {"worker": "W1", "attr": "both"})
    assert val.validate_task(s, t, art).valid
    from PIL import Image
    img = Image.open(art.png_path).convert("RGB")
    img.putpixel((500, 500), (1, 2, 3))
    tampered = tmp_path / "t.png"
    img.save(tampered)
    bad = renderer.RenderArtifact(art.path, tampered, art.svg_path, art.renderer_version, art.sha256, art.png_sha256)
    assert "render_hash_mismatch" in codes(s, t, image=bad)


def test_stale_relations_are_detected():
    s = room()
    stale = s.with_objects(s.objects, relations=({"type": "inside_zone", "subject": "worker_1", "object": "zone_1"},))
    t = task_for(s, "attribute", {"worker": "W1", "attr": "both"})
    assert "relations_stale" in codes(stale, replace(t, scene_id=stale.scene_id))


def test_dataset_level_duplicates(ds):
    scenes = {t.scene_id: ds.scene(t.scene_id) for t in ds.tasks}
    assert val.validate_dataset(ds.tasks, scenes)["ok"]
    dup = val.validate_dataset(ds.tasks + [ds.tasks[0]], scenes)
    assert not dup["ok"] and dup["issues"]["duplicate_task_ids"]
