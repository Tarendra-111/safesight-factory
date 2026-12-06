"""Command line: generate -> validate -> evaluate -> report, plus one-command demo and inspection."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from . import renderer, rules, scorer, validator
from .adapters import AdapterConfigError, get_adapter
from .analysis import ModelRun
from .config import PipelineConfig, load_config
from .dataset import BuildResult, Dataset, build_dataset
from .domain import ModelResponse
from .mutation_testing import mutation_markdown, run_mutation_testing, write_mutation_report
from .report import BASELINES, build_report, findings_markdown, write_report
from .runner import run_adapter

DEFAULT_DEMO_ADAPTERS = ("random", "prior", "sim:weak", "sim:medium", "sim:strong")


def _say(msg: str) -> None:
    print(msg, flush=True)


def load_runs(ds: Dataset) -> list[ModelRun]:
    runs: list[ModelRun] = []
    for path in sorted((ds.root / "results").glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        responses = {r["task_id"]: ModelResponse.from_dict(r) for r in rows}
        runs.append(ModelRun(rows[0]["adapter"], any(r.get("simulated") for r in rows),
                             scorer.score_all(ds.tasks, responses), responses))
    runs.sort(key=lambda r: (r.simulated, r.name in BASELINES, r.name))
    return runs


def revalidate(ds: Dataset) -> dict[str, Any]:
    """Re-check every stored task from disk (schema, visibility, margins, leakage, render integrity)."""
    results, bad = [], []
    for t in ds.tasks:
        scene = ds.scene(t.scene_id)
        art = ds.artifact(t.scene_id)
        r = validator.validate_task(scene, t, art, margin=int(ds.manifest["config"]["margin_px"]))
        results.append(r.to_dict())
        if not r.valid:
            bad.append({"task": t.task_id, "errors": list(r.errors), "details": list(r.details)})
    scenes = {t.scene_id: ds.scene(t.scene_id) for t in ds.tasks}
    dataset_checks = validator.validate_dataset(ds.tasks, scenes)
    summary = {"tasks": len(ds.tasks), "invalid": len(bad), "invalid_tasks": bad, "dataset_checks": dataset_checks}
    (ds.root / "validation").mkdir(exist_ok=True)
    (ds.root / "validation" / "revalidation.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1), encoding="utf-8")
    return summary


@dataclass
class DemoResult:
    root: Path
    manifest: dict[str, Any]
    answer_hashes: dict[str, str]
    report_path: Path
    runs: list[ModelRun]


def run_demo(seed: int | None = None, task_count: int | None = None, output_dir: Path | str = "artifacts/demo", *,
             config: PipelineConfig | None = None, adapters: tuple[str, ...] = DEFAULT_DEMO_ADAPTERS,
             concurrency: int = 1, quiet: bool = True) -> DemoResult:
    """generate -> validate -> evaluate (every adapter) -> report, in one call."""
    cfg = config or PipelineConfig()
    changes = {k: v for k, v in (("seed", seed), ("task_count", task_count)) if v is not None}
    if changes:
        cfg = PipelineConfig.from_dict({**cfg.to_dict(), **changes})
    say = (lambda m: None) if quiet else _say
    root = Path(output_dir)
    say(f"[1/4] generating {cfg.task_count} tasks (seed {cfg.seed}) ...")
    built: BuildResult = build_dataset(cfg, root)
    ds = Dataset.load(root)
    say(f"[2/4] validating {len(ds.tasks)} tasks from disk ...")
    summary = revalidate(ds)
    if summary["invalid"]:
        raise RuntimeError(f"validation failed for {summary['invalid']} tasks: {summary['invalid_tasks'][:2]}")
    say(f"[3/4] evaluating adapters: {', '.join(adapters)}")
    for spec in adapters:
        adapter = get_adapter(spec, tasks=ds.by_id, seed=cfg.seed)
        run_adapter(adapter, ds, concurrency=concurrency, force=True)
    say("[4/4] writing report ...")
    runs = load_runs(ds)
    report = build_report(runs, ds.tasks, ds.manifest)
    path = write_report(report, ds, runs, root / "report.html")
    (root / "findings.md").write_text(findings_markdown(report), encoding="utf-8")
    write_mutation_report(ds, run_mutation_testing(ds))
    return DemoResult(root, ds.manifest, built.answer_hashes, path, runs)


def _print_summary(ds: Dataset) -> None:
    runs = load_runs(ds)
    if not runs:
        return
    _say(f"{'model':<22}{'overall':>8}  perception  spatial  reasoning  flip-pair")
    report = build_report(runs, ds.tasks, ds.manifest)
    for m in report.models:
        g = lambda k: f"{100 * m['by_layer'].get(k, {}).get('accuracy', 0):>5.0f}%"
        fp = m["pairs"]["flip_pair_accuracy"]
        name = m["name"] + (" (SIM)" if m["simulated"] else "")
        _say(f"{name:<22}{100 * m['overall']['accuracy']:>7.0f}%  {g('perception'):>9}  {g('spatial'):>7}  {g('reasoning'):>9}  {('n/a' if fp is None else f'{100 * fp:.0f}%'):>9}")


def cmd_inspect(ds: Dataset, group: str | None, out: Path) -> Path:
    pairs = ds.mutation_report()["pairs"]
    flips = [p for p in pairs if p["flipped"]]
    pair = next((p for p in pairs if p["group"] == group), None) if group else (flips[0] if flips else (pairs[0] if pairs else None))
    if pair is None:
        raise SystemExit("no counterfactual pair found")
    bt, vt = ds.by_id[pair["base_task"]], ds.by_id[pair["variant_task"]]
    _say(f"pair {pair['group']}: mutation={pair['mutation']} target={pair['target']}")
    _say(f"question: {bt.question[-160:]}")
    _say(f"reference answer: {pair['base_answer']!r} -> {pair['variant_answer']!r}  ({'FLIPS' if pair['flipped'] else 'control: must not change'})")
    _say(f"facts changed: {pair['facts_changed']}")
    a, b = Image.open(ds.image_path(bt.scene_id)).convert("RGB"), Image.open(ds.image_path(vt.scene_id)).convert("RGB")
    canvas = Image.new("RGB", (a.width * 2 + 30, a.height + 60), "#e8ecef")
    canvas.paste(a, (10, 50))
    canvas.paste(b, (a.width + 20, 50))
    d = ImageDraw.Draw(canvas)
    d.text((14, 16), f"BEFORE  answer = {pair['base_answer']}", fill="#16202b")
    d.text((a.width + 24, 16), f"AFTER ({pair['mutation']})  answer = {pair['variant_answer']}", fill="#16202b")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    _say(f"side-by-side image: {out}")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="safesight", description="SafeSight Factory: neuro-symbolic visual task factory")
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="generate a verified dataset")
    g.add_argument("--config", default="configs/demo.yaml")
    g.add_argument("--output")
    g.add_argument("--seed", type=int)
    g.add_argument("--task-count", type=int)
    v = sub.add_parser("validate", help="re-validate a dataset from disk")
    v.add_argument("--input", required=True)
    e = sub.add_parser("evaluate", help="run model adapters over a dataset")
    e.add_argument("--input", required=True)
    e.add_argument("--adapter", action="append", help="random | prior | mock | sim:<strong|medium|weak> | anthropic[:model] | openai[:model] | blind:<adapter>")
    e.add_argument("--concurrency", type=int, default=1)
    e.add_argument("--limit", type=int)
    e.add_argument("--force", action="store_true")
    r = sub.add_parser("report", help="write the HTML + JSON report")
    r.add_argument("--input", required=True)
    r.add_argument("--output")
    d = sub.add_parser("demo", help="generate -> validate -> evaluate -> report")
    d.add_argument("--config", default="configs/demo.yaml")
    d.add_argument("--output")
    d.add_argument("--seed", type=int)
    d.add_argument("--task-count", type=int)
    d.add_argument("--adapter", action="append")
    mu = sub.add_parser("mutate", help="mutation-test the validator: inject defects, expect rejections")
    mu.add_argument("--input", required=True)
    mu.add_argument("--per-kind", type=int, default=20)
    i = sub.add_parser("inspect", help="show a counterfactual pair")
    i.add_argument("--input", required=True)
    i.add_argument("--group")
    i.add_argument("--output")
    s = sub.add_parser("dashboard", help="launch the Streamlit dashboard")
    s.add_argument("--input", required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command in ("generate", "demo"):
            cfg = load_config(args.config)
            changes = {k: v for k, v in (("seed", args.seed), ("task_count", args.task_count)) if v is not None}
            if changes:
                cfg = PipelineConfig.from_dict({**cfg.to_dict(), **changes})
            out = Path(args.output or cfg.output_dir)
            if args.command == "generate":
                res = build_dataset(cfg, out, progress=None)
                c = res.manifest["counts"]
                _say(f"generated {c['tasks']} tasks / {c['scenes']} scenes / {c['pairs']} counterfactual pairs in {res.manifest['build_seconds']}s -> {out}")
                return 0
            demo = run_demo(config=cfg, output_dir=out, adapters=tuple(args.adapter or DEFAULT_DEMO_ADAPTERS), quiet=False)
            _print_summary(Dataset.load(out))
            _say(f"report: {demo.report_path}")
            return 0
        ds = Dataset.load(args.input)
        if args.command == "validate":
            summary = revalidate(ds)
            ok = summary["invalid"] == 0 and summary["dataset_checks"]["ok"]
            _say(f"{summary['tasks'] - summary['invalid']}/{summary['tasks']} tasks valid; dataset checks {'clean' if summary['dataset_checks']['ok'] else 'ISSUES'}")
            for b in summary["invalid_tasks"][:5]:
                _say(f"  invalid {b['task']}: {b['errors']}")
            return 0 if ok else 1
        if args.command == "evaluate":
            for spec in (args.adapter or ["random"]):
                adapter = get_adapter(spec, tasks=ds.by_id, seed=ds.manifest["config"]["seed"])
                _, scores = run_adapter(adapter, ds, concurrency=args.concurrency, force=args.force, limit=args.limit)
                acc = sum(s.correct for s in scores) / max(1, len(scores))
                _say(f"{adapter.name}: {100 * acc:.1f}% over {len(scores)} tasks{' (SIMULATED)' if getattr(adapter, 'simulated', False) else ''}")
            return 0
        if args.command == "report":
            runs = load_runs(ds)
            if not runs:
                raise SystemExit("no results found; run `safesight evaluate` first")
            rep = build_report(runs, ds.tasks, ds.manifest)
            path = write_report(rep, ds, runs, Path(args.output or ds.root / "report.html"))
            (ds.root / "findings.md").write_text(findings_markdown(rep), encoding="utf-8")
            _print_summary(ds)
            _say(f"report: {path}")
            return 0
        if args.command == "mutate":
            result = run_mutation_testing(ds, args.per_kind)
            write_mutation_report(ds, result)
            _say(mutation_markdown(result))
            return 0 if result["killed"] == result["applied"] and not result["controls"]["false_rejects"] else 1
        if args.command == "inspect":
            cmd_inspect(ds, args.group, Path(args.output or ds.root / "inspect_pair.png"))
            return 0
        if args.command == "dashboard":
            dash = Path(__file__).with_name("dashboard.py")
            return subprocess.call([sys.executable, "-m", "streamlit", "run", str(dash), "--", "--input", str(ds.root)])
    except AdapterConfigError as exc:
        _say(f"adapter error: {exc}")
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
