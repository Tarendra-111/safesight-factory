import pytest

from safesight.config import PipelineConfig, load_config
from safesight.domain import (BoundingBox, ContractError, SceneObject, SceneSpec, TaskSpec, canonical_json,
                              derive_seed, scene_id_for)
from safesight.scene_factory import generate_scene


def test_scene_round_trip_is_exact():
    s = generate_scene(7, 2, "warehouse_safety")
    assert SceneSpec.from_dict(s.to_dict()) == s
    assert SceneSpec.from_dict(s.to_dict()).content_hash() == s.content_hash()


def test_task_round_trip(ds):
    t = ds.tasks[0]
    assert TaskSpec.from_dict(t.to_dict()) == t


def test_invalid_contracts_are_rejected():
    with pytest.raises(ContractError):
        BoundingBox(0, 0, 0, 5)
    with pytest.raises(ContractError):
        SceneObject("x", "dragon", BoundingBox(0, 0, 1, 1), {}, 0)
    with pytest.raises(ContractError):
        TaskSpec("t", "s", "telepathy", "q", "boolean", True, (), 1)
    with pytest.raises(ContractError):
        TaskSpec("t", "s", "relation", "q", "boolean", True, (), 0)


def test_scene_id_is_content_addressed():
    s = generate_scene(3, 1, "warehouse_safety")
    assert scene_id_for(list(s.objects), s.width, s.height) == s.scene_id
    assert derive_seed("a", 1) == derive_seed("a", 1) != derive_seed("a", 2)
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_demo_config_loads_and_unknown_keys_fail_closed(tmp_path):
    cfg = load_config("configs/demo.yaml")
    assert cfg.seed == 20261122 and "hazard_rule" in cfg.capabilities
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\nflavour: spicy\n")
    with pytest.raises(ContractError):
        load_config(bad)
    with pytest.raises(ContractError):
        PipelineConfig(task_count=0)
    with pytest.raises(ContractError):
        PipelineConfig(capabilities=("nope",))
    with pytest.raises(ContractError):
        PipelineConfig(margin_px=99)
