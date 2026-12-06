from pathlib import Path

import shutil

import pytest

from safesight import validator as val
from safesight.adapters import AdapterConfigError, BlindAdapter, RandomAdapter, get_adapter
from safesight.analysis import ModelRun
from safesight.cli import load_runs, main
from safesight.mutation_testing import MUTATIONS, mutation_markdown, run_mutation_testing
from safesight.report import build_report, findings_markdown
from safesight.runner import run_adapter

ROOT = Path(__file__).resolve().parents[1]


def test_validator_kills_every_injected_defect_and_accepts_honest_tasks(ds):
    r = run_mutation_testing(ds, per_kind=8)
    assert r["controls"]["false_rejects"] == [] and r["survivors"] == []
    assert r["killed"] == r["applied"] > 60 and r["kill_rate"] == 1.0
    assert {m.name for m in MUTATIONS} == set(r["mutations"])
    applied = {n for n, p in r["mutations"].items() if p["applied"]}
    assert "boundary_nudge" in applied and "occlude_evidence" in applied
    assert "100%" in mutation_markdown(r)


def test_mutation_testing_can_fail_so_a_pass_means_something(ds, monkeypatch):
    monkeypatch.setattr(val, "_leak_errors", lambda scene, task: [])             # sabotage the leakage check
    r = run_mutation_testing(ds, per_kind=5)
    assert r["kill_rate"] < 1.0
    assert {s["mutation"] for s in r["survivors"]} == {"leak_object_id", "leak_coordinates"}


def test_sabotaged_margin_check_is_also_noticed(ds, monkeypatch):
    real = val.rules.derive_answer

    def blind_to_tolerance(scene, cap, params=None, vis=None, tol=0):
        return real(scene, cap, params, vis=vis, tol=0)                           # ignores +/- margin
    monkeypatch.setattr(val.rules, "derive_answer", blind_to_tolerance)
    r = run_mutation_testing(ds, per_kind=5)
    assert any(s["mutation"] == "boundary_nudge" for s in r["survivors"])


def test_cli_mutate_exit_code(ds):
    assert main(["mutate", "--input", str(ds.root), "--per-kind", "3"]) == 0
    assert (ds.root / "validation" / "MUTATION_TESTING.md").exists()


def test_blind_adapter_hides_the_image_but_keeps_the_prompt(tmp_path):
    seen = []

    class Spy:
        name, simulated = "spy", False

        def answer(self, image_path, question):
            seen.append((Path(image_path), question))
            from safesight.domain import ModelResponse
            return ModelResponse("", "yes", None, 1, None)

    real_image = tmp_path / "t-1" / "image.png"
    real_image.parent.mkdir()
    real_image.write_bytes(b"real")
    b = BlindAdapter(Spy())
    b.answer(real_image, "Is it unsafe? yes or no")
    path, q = seen[0]
    assert b.name == "blind-spy" and q == "Is it unsafe? yes or no" and path != real_image and path.exists()
    from PIL import Image
    assert Image.open(path).size == (960, 640)
    assert get_adapter("blind:random").name == "blind-random"
    with pytest.raises(AdapterConfigError):
        get_adapter("blind:sim:strong", tasks={})


def _fresh_results(ds):
    shutil.rmtree(ds.root / "results", ignore_errors=True)          # other tests share this session dataset


def test_findings_report_marks_sim_rows_and_computes_image_gain(ds):
    _fresh_results(ds)
    run_adapter(get_adapter("random", seed=1), ds, force=True)
    run_adapter(get_adapter("blind:random", seed=1), ds, force=True)
    run_adapter(get_adapter("sim:strong", tasks=ds.by_id), ds, force=True)
    runs = load_runs(ds)
    text = findings_markdown(build_report(runs, ds.tasks, ds.manifest))
    assert "No real model has been evaluated yet" in text and "(SIM)" in text
    assert "blind control" in text and "image gain" in text
    assert "95% CI" in text and "Caveats" in text


def test_findings_with_a_real_model_row_lists_strengths_and_weaknesses(ds):
    _fresh_results(ds)
    run_adapter(get_adapter("prior"), ds, force=True)
    runs = load_runs(ds)
    named = [ModelRun("claude-test", False, r.scores, r.responses) if r.name == "prior" else r for r in runs]
    text = findings_markdown(build_report(named, ds.tasks, ds.manifest))
    assert "## claude-test" in text and "Strongest" in text and "Weakest" in text and "No real model" not in text


def test_docker_files_are_present_and_consistent():
    df = (ROOT / "Dockerfile").read_text()
    assert df.startswith("# Repeatable run") and "ENTRYPOINT" in df and "COPY src" in df and "pip install" in df
    assert ".venv" in (ROOT / ".dockerignore").read_text()
