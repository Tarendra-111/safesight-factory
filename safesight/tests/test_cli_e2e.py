import os
import time
from pathlib import Path

import pytest

from safesight.cli import main, run_demo
from safesight.config import PipelineConfig


DASHBOARD = str(Path(__file__).resolve().parents[1] / "src" / "safesight" / "dashboard.py")


def test_cli_pipeline_generate_validate_evaluate_report_inspect(tmp_path, capsys):
    out = str(tmp_path / "ds")
    assert main(["generate", "--config", "configs/demo.yaml", "--output", out, "--task-count", "16"]) == 0
    assert main(["validate", "--input", out]) == 0
    assert main(["evaluate", "--input", out, "--adapter", "random", "--adapter", "prior", "--adapter", "sim:medium", "--adapter", "mock"]) == 0
    text = capsys.readouterr().out
    assert "mock-oracle: 100.0%" in text and "(SIMULATED)" in text
    rep = tmp_path / "r.html"
    assert main(["report", "--input", out, "--output", str(rep)]) == 0 and rep.exists() and rep.with_suffix(".json").exists()
    png = tmp_path / "pair.png"
    assert main(["inspect", "--input", out, "--output", str(png)]) == 0 and png.stat().st_size > 5000


def test_cli_fails_cleanly(tmp_path, monkeypatch, capsys):
    out = str(tmp_path / "ds")
    main(["generate", "--config", "configs/demo.yaml", "--output", out, "--task-count", "4"])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["evaluate", "--input", out, "--adapter", "anthropic"]) == 2
    assert "API key not set" in capsys.readouterr().out
    assert main(["evaluate", "--input", out, "--adapter", "nonsense"]) == 2
    with pytest.raises(SystemExit):
        main(["report", "--input", out])                                    # no results yet
    # a corrupted image makes validate exit non-zero instead of passing silently
    scene_png = next((tmp_path / "ds" / "images").glob("*.png"))
    scene_png.write_bytes(b"not a png")
    assert main(["validate", "--input", out]) == 1


def test_run_demo_is_reproducible_and_complete(tmp_path):
    a = run_demo(seed=20261122, task_count=14, output_dir=tmp_path / "a")
    b = run_demo(seed=20261122, task_count=14, output_dir=tmp_path / "b")
    assert a.answer_hashes == b.answer_hashes and a.manifest["reproducibility"] == b.manifest["reproducibility"]
    assert a.report_path.exists() and (tmp_path / "a" / "manifest.json").exists()
    assert {r.name for r in a.runs} >= {"random", "prior", "sim-strong"}
    assert any(r.simulated for r in a.runs) and not next(r for r in a.runs if r.name == "random").simulated


def test_hundred_tasks_generate_and_validate_within_the_performance_budget(tmp_path):
    t0 = time.time()
    run_demo(task_count=100, output_dir=tmp_path / "perf", adapters=("random",))
    assert time.time() - t0 < 60, "architecture target: 100 tasks generated + validated in under 60 s"


def test_dashboard_renders_without_errors(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    run_demo(task_count=14, output_dir=tmp_path / "d", adapters=("random", "sim:strong"))
    os.environ["SAFESIGHT_DIR"] = str(tmp_path / "d")
    try:
        at = AppTest.from_file(DASHBOARD, default_timeout=90).run()
    finally:
        os.environ.pop("SAFESIGHT_DIR")
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 5 and len(at.dataframe) >= 3
    at2 = AppTest.from_file(DASHBOARD, default_timeout=30)
    os.environ["SAFESIGHT_DIR"] = str(tmp_path / "missing")
    try:
        at2.run()
    finally:
        os.environ.pop("SAFESIGHT_DIR")
    assert at2.error                                                         # a friendly error, not a stack trace crash


def test_config_override_flows_through_run_demo(tmp_path):
    cfg = PipelineConfig(task_count=6, capabilities=("count_visible",), pair_share=0.0)
    res = run_demo(config=cfg, output_dir=tmp_path / "c", adapters=("prior",))
    assert res.manifest["counts"]["tasks"] == 6 and set(res.manifest["distribution"]["capability"]) == {"count_visible"}
