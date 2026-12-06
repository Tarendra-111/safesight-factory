import json
from dataclasses import fields
from pathlib import Path

import pytest

from safesight import cli, rules
from safesight.config import PipelineConfig
from safesight.dataset import Dataset, PublicTask, build_dataset, build_model_prompt
from safesight.domain import CAPABILITIES
from safesight.runner import run_adapter


def test_bundle_layout_and_public_payload(ds):
    t = ds.tasks[0]
    b = ds.bundle(t.task_id)
    assert {p.name for p in b.iterdir()} == {"public_task.json", "ground_truth.json", "scene.json", "image.png", "validation.json"}
    public = json.loads((b / "public_task.json").read_text())
    assert set(public) == {"task_id", "question", "image", "prompt_version"}
    assert "reference_answer" in json.loads((b / "ground_truth.json").read_text())


def test_public_directory_holds_only_question_and_image(ds):
    for pt in ds.public_tasks()[:10]:
        assert {p.name for p in pt.image_path.parent.iterdir()} == {"public_task.json", "image.png"}
    assert {f.name for f in fields(PublicTask)} == {"task_id", "question", "image_path"}


def test_prompt_is_built_from_public_fields_only(ds):
    for t in ds.tasks[:25]:
        image, prompt = build_model_prompt(ds.public_dir(t.task_id))
        assert image.exists() and t.question in prompt
        assert not any(o.object_id in prompt for o in ds.scene(t.scene_id).objects)
        for banned in ("ground_truth", "reference_answer", "evidence", "scene.json", "counterfactual_group"):
            assert banned not in prompt


def test_adapters_only_ever_see_public_inputs(ds):
    seen = []

    class Spy:
        name, simulated = "spy", False

        def answer(self, image_path, question):
            seen.append((Path(image_path), question))
            from safesight.domain import ModelResponse
            return ModelResponse("", "yes", None, 1, None)

    run_adapter(Spy(), ds, force=True, limit=15)
    assert len(seen) == 15
    for path, question in seen:
        assert path.parent.parent.name == "public" and {p.name for p in path.parent.iterdir()} == {"public_task.json", "image.png"}
        assert ds.by_id[path.parent.name].question in question


def test_png_has_no_embedded_metadata(ds):
    from PIL import Image
    with Image.open(ds.image_path(ds.tasks[0].scene_id)) as im:
        assert set(im.info) <= {"dpi"}


def test_manifest_counts_and_all_capabilities_present(built):
    res, ds = built
    m = res.manifest
    assert m["counts"]["tasks"] == 60 == len(ds.tasks)
    assert set(m["distribution"]["capability"]) == set(CAPABILITIES)
    assert m["validation"]["all_checks_passed"] and m["validation"]["dataset_checks"]
    assert m["validation"]["mutation_locality"].split("/")[0] == m["validation"]["mutation_locality"].split("/")[1]
    assert len(m["variation"]["rule_outcomes"]) >= 4 and m["variation"]["independent_dimensions"] >= 6


def test_difficulty_and_layer_coverage(built):
    d = built[0].manifest["distribution"]
    assert set(d["difficulty"]) == {"1", "2", "3", "4"} and set(d["layer"]) == {"perception", "spatial", "reasoning"}


def test_boolean_answers_are_not_degenerate(ds):
    by_group = ds.manifest["distribution"]["answers_by_group"]
    for group in ("attribute", "relation/exit_obstructed", "relation/worker_in_zone"):
        counts = by_group.get(group)
        if counts and sum(counts.values()) >= 6:
            assert min(counts.values()) / sum(counts.values()) >= 0.15, (group, counts)


def test_pairs_flip_or_hold_and_share_a_question(ds):
    pairs = ds.mutation_report()["pairs"]
    assert pairs and any(p["flipped"] for p in pairs) and any(not p["flipped"] for p in pairs)
    for p in pairs:
        b, v = ds.by_id[p["base_task"]], ds.by_id[p["variant_task"]]
        assert b.question == v.question and b.params == v.params and b.counterfactual_group == v.counterfactual_group == p["group"]
        assert (b.reference_answer != v.reference_answer) == p["flipped"]
        assert v.pair_role == ("flip" if p["flipped"] else "control") and b.pair_role == "base"
        assert p["locality_ok"] and b.scene_id != v.scene_id
        sb, sv = ds.scene(b.scene_id), ds.scene(v.scene_id)
        assert sv.metadata["parent"] == sb.scene_id


def test_probe_links_resolve(ds):
    for t in ds.tasks:
        if t.role == "composite":
            for pid in t.probe_ids:
                assert ds.by_id[pid].scene_id == t.scene_id and ds.by_id[pid].role == "probe"


def test_revalidation_from_disk_is_clean(ds):
    summary = cli.revalidate(ds)
    assert summary["invalid"] == 0 and summary["dataset_checks"]["ok"]


def test_stored_scene_facts_match_a_fresh_derivation(ds):
    for sid in list({t.scene_id for t in ds.tasks})[:15]:
        rec = ds.scene_record(sid)
        assert rec["facts"] == json.loads(json.dumps(rules.derive_facts(ds.scene(sid))))


@pytest.mark.parametrize("n", [1, 2, 3, 7])
def test_task_count_is_exact(tmp_path, n):
    res = build_dataset(PipelineConfig(task_count=n, output_dir=str(tmp_path)), tmp_path)
    assert len(res.tasks) == n == len(Dataset.load(tmp_path).tasks)


def test_reproducibility_same_seed_same_everything(tmp_path):
    a = build_dataset(PipelineConfig(seed=99, task_count=24), tmp_path / "a")
    b = build_dataset(PipelineConfig(seed=99, task_count=24), tmp_path / "b")
    c = build_dataset(PipelineConfig(seed=100, task_count=24), tmp_path / "c")
    assert a.answer_hashes == b.answer_hashes != c.answer_hashes
    assert a.manifest["reproducibility"] == b.manifest["reproducibility"]
    assert [t.question for t in a.tasks] == [t.question for t in b.tasks]
    assert a.manifest["image_hashes"] == b.manifest["image_hashes"]


def test_heldout_split_uses_unseen_phrasings(tmp_path):
    res = build_dataset(PipelineConfig(seed=5, task_count=20, split="heldout"), tmp_path)
    assert {t.template_id for t in res.tasks} == {"c"} and all(t.heldout for t in res.tasks)


def test_subset_of_capabilities_is_respected(tmp_path):
    cfg = PipelineConfig(task_count=12, capabilities=("count_visible", "attribute"), pair_share=0.0, output_dir=str(tmp_path))
    res = build_dataset(cfg, tmp_path)
    assert {t.capability for t in res.tasks} <= {"count_visible", "attribute"} and len(res.tasks) == 12
