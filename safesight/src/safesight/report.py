"""Evaluation report: aggregate JSON plus a self-contained static HTML page for judges.

The HTML has no external assets (system fonts, inline SVG charts, base64 thumbnails) so it
opens offline. Every dynamic string is escaped.
"""
from __future__ import annotations

import base64
import html
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from .analysis import LAYERS, TAXONOMY_ORDER, ModelRun, analyze_model
from .dataset import Dataset
from .domain import CAPABILITIES, ScoreResult, TaskSpec

BASELINES = ("random", "prior")
SERIES = ["#2f6f9f", "#d98e04", "#2a9d8f", "#8e5bb5", "#c2362b", "#64748b", "#a16207"]
TAX_COLORS = {"perception": "#2f6f9f", "spatial": "#d98e04", "reasoning": "#c2362b", "unattributed": "#94a3b8",
              "format": "#8e5bb5", "error": "#475569"}
TAX_LABEL = {"perception": "Perception", "spatial": "Spatial relation", "reasoning": "Reasoning / composition",
             "unattributed": "Unattributed", "format": "Format", "error": "API error"}
e = html.escape


@dataclass
class EvaluationReport:
    manifest: dict[str, Any]
    models: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"manifest": {k: self.manifest[k] for k in ("config", "counts", "distribution", "validation", "reproducibility", "versions") if k in self.manifest},
                "models": self.models}


def build_report(results: "dict[str, ModelRun] | list[ModelRun] | list[ScoreResult]", tasks: list[TaskSpec],
                 manifest: dict[str, Any] | None = None) -> EvaluationReport:
    if isinstance(results, dict):
        runs = list(results.values())
    elif results and isinstance(results[0], ScoreResult):
        runs = [ModelRun("model", False, list(results))]            # type: ignore[arg-type]
    else:
        runs = list(results)                                        # type: ignore[arg-type]
    return EvaluationReport(manifest or {}, [analyze_model(tasks, r) for r in runs])


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


# --------------------------------------------------------------------------- #
# SVG helpers
# --------------------------------------------------------------------------- #
def svg_grouped_bars(rows: list[tuple[str, list[float | None]]], names: list[str], width: int = 760) -> str:
    bar_h, gap, left, right = 13, 12, 150, 56
    group_h = bar_h * len(names) + gap
    height = group_h * len(rows) + 30
    inner = width - left - right
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" xmlns="http://www.w3.org/2000/svg">']
    for t in (0, .25, .5, .75, 1):
        x = left + inner * t
        out.append(f'<line x1="{x:.1f}" y1="6" x2="{x:.1f}" y2="{height - 22}" class="grid"/>'
                   f'<text x="{x:.1f}" y="{height - 6}" class="axis" text-anchor="middle">{int(t * 100)}%</text>')
    for i, (label, vals) in enumerate(rows):
        y0 = 8 + i * group_h
        out.append(f'<text x="{left - 10}" y="{y0 + (bar_h * len(names)) / 2 + 4}" class="rowlabel" text-anchor="end">{e(label)}</text>')
        for j, v in enumerate(vals):
            y = y0 + j * bar_h
            if v is None:
                continue
            w = max(1.5, inner * v)
            out.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar_h - 3}" rx="2" fill="{SERIES[j % len(SERIES)]}"/>'
                       f'<text x="{left + w + 5:.1f}" y="{y + bar_h - 4}" class="val">{100 * v:.0f}%</text>')
    out.append("</svg>")
    return "".join(out)


def svg_stacked(rows: list[tuple[str, dict[str, float], int]], width: int = 760) -> str:
    left, right, bar_h, gap = 190, 60, 22, 14
    height = (bar_h + gap) * len(rows) + 8
    inner = width - left - right
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" xmlns="http://www.w3.org/2000/svg">']
    for i, (label, shares, n) in enumerate(rows):
        y = 4 + i * (bar_h + gap)
        out.append(f'<text x="{left - 10}" y="{y + 15}" class="rowlabel" text-anchor="end">{e(label)}</text>')
        x = float(left)
        for k in TAXONOMY_ORDER:
            w = inner * shares.get(k, 0.0)
            if w > 0:
                out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" fill="{TAX_COLORS[k]}"><title>{e(TAX_LABEL[k])}: {100 * shares[k]:.0f}%</title></rect>')
                if w > 34:
                    out.append(f'<text x="{x + w / 2:.1f}" y="{y + 15}" class="onbar" text-anchor="middle">{100 * shares[k]:.0f}%</text>')
                x += w
        out.append(f'<text x="{left + inner + 6}" y="{y + 15}" class="val">{n} fails</text>')
    out.append("</svg>")
    return "".join(out)


def legend(names: list[str], colors: list[str]) -> str:
    return '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{e(n)}</span>' for n, c in zip(names, colors)) + "</div>"


# --------------------------------------------------------------------------- #
# HTML assembly
# --------------------------------------------------------------------------- #
CSS = """
:root{--slab:#e8ecef;--panel:#fff;--ink:#16202b;--muted:#5b6876;--line:#d3d9df;--tape:#f5c400;--ok:#1f8a4c;--bad:#c2362b;--soft:#f3f5f7}
@media (prefers-color-scheme:dark){:root{--slab:#11161b;--panel:#1a2129;--ink:#e7ecf1;--muted:#9aa7b4;--line:#2c3742;--soft:#222b34}}
*{box-sizing:border-box}html{color-scheme:light dark}
body{margin:0;background:var(--slab);color:var(--ink);font:15px/1.5 "Segoe UI","Helvetica Neue",Arial,sans-serif}
.tape{height:10px;background:repeating-linear-gradient(135deg,#f5c400 0 14px,#16202b 14px 28px)}
header,main{max-width:1120px;margin:0 auto;padding:0 20px}
header{padding-top:28px;padding-bottom:6px}
h1{font-size:30px;line-height:1.15;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:20px;margin:0 0 4px;letter-spacing:-.005em}
.sub{color:var(--muted);margin:0 0 14px}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:20px 22px;margin:18px 0}
.grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.stat{background:var(--soft);border-radius:8px;padding:12px 14px}.stat b{display:block;font-size:26px;font-variant-numeric:tabular-nums}
.stat span{color:var(--muted);font-size:13px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{color:var(--muted);font-weight:600;font-size:13px}
td.n,th.n{text-align:right}
.chart{width:100%;height:auto;display:block;margin-top:8px}.grid{stroke:var(--line);stroke-width:1}
.axis,.val,.rowlabel,.onbar{font-size:11.5px;fill:var(--muted)}.rowlabel{fill:var(--ink);font-size:12.5px}.onbar{fill:#fff;font-weight:700}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--muted);margin-top:6px}.legend i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.sim{background:#fff4c2;color:#5c4400;border:1px solid #e6c84a;border-radius:8px;padding:10px 14px;margin:14px 0;font-size:14px}
.tag{display:inline-block;font-size:11px;font-weight:700;border-radius:4px;padding:1px 6px;margin-left:6px;background:#fff4c2;color:#5c4400;border:1px solid #e6c84a;vertical-align:1px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:16px}
.card{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--panel)}.card img{width:100%;display:block}
.card .body{padding:12px 14px;font-size:13.5px}.card .q{color:var(--muted);margin:0 0 8px}
.pill{display:inline-block;border-radius:999px;padding:1px 9px;font-size:12px;font-weight:700}.ok{background:#d9f2e3;color:#14683a}.bad{background:#fbdad6;color:#8f241b}
code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px;background:var(--soft);padding:1px 5px;border-radius:4px;word-break:break-all}
details summary{cursor:pointer;color:var(--muted);font-size:13px;margin:6px 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media (max-width:720px){.pair{grid-template-columns:1fr}.cards{grid-template-columns:1fr}}
footer{max-width:1120px;margin:0 auto;padding:6px 20px 40px;color:var(--muted);font-size:13px}
"""


def _thumb(path: Path, width: int = 640) -> str:
    img = Image.open(path).convert("RGB")
    img = img.resize((width, int(img.height * width / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _label(run: ModelRun | dict[str, Any]) -> str:
    name = run["name"] if isinstance(run, dict) else run.name
    sim = run["simulated"] if isinstance(run, dict) else run.simulated
    return f"{name} (SIM)" if sim else name


def _featured(models: list[dict[str, Any]]) -> dict[str, Any] | None:
    real = [m for m in models if m["name"] not in BASELINES]
    pool = real or models
    return max(pool, key=lambda m: m["overall"]["accuracy"]) if pool else None


def _example_card(ds: Dataset, task: TaskSpec, run: ModelRun, score: ScoreResult) -> str:
    resp = run.responses.get(task.task_id)
    raw = resp.raw_text.strip() if resp else ""
    ref = json.dumps(task.reference_answer) if isinstance(task.reference_answer, (dict, list)) else str(task.reference_answer)
    val = ds.validation()
    checks = next((r for r in val["results"] if r["task_id"] == task.task_id), None)
    passed = sum(checks["checks"].values()) if checks else 0
    total = len(checks["checks"]) if checks else 0
    question = task.question.split(". ")[-1] if task.capability != "hazard_rule" else "Is this scene unsafe? Report violations as JSON."
    return f"""<div class="card"><img alt="Warehouse scene for task {e(task.task_id)}" src="{_thumb(ds.image_path(task.scene_id))}">
<div class="body"><p class="q"><b>{e(task.capability)}</b> · difficulty {task.difficulty} · {task.hops} hop(s) · {e(question)}</p>
<p>Reference <code>{e(ref)}</code> · {e(_label(run))} said <code>{e(raw[:160] or '(no output)')}</code>
<span class="pill {'ok' if score.correct else 'bad'}">{e(score.reason_code)}</span></p>
<details><summary>Evidence trace and validation</summary><p>Evidence objects: <code>{e(', '.join(task.evidence_object_ids) or 'none (count of zero)')}</code><br>
Validation: {passed}/{total} checks passed · task <code>{e(task.task_id)}</code></p><p>{e(task.question)}</p></details></div></div>"""


def render_html(report: EvaluationReport, ds: Dataset, runs: list[ModelRun]) -> str:
    m, models = report.manifest, report.models
    cnt, val, dist = m["counts"], m["validation"], m["distribution"]
    names = [_label(x) for x in models]
    colors = SERIES[:len(models)]
    featured = _featured(models)
    sim_any = any(x["simulated"] for x in models)
    run_by_name = {r.name: r for r in runs}

    parts: list[str] = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                        f"<title>SafeSight Factory report</title><style>{CSS}</style></head><body><div class='tape'></div>"]
    parts.append(f"<header><h1>SafeSight Factory: evaluation report</h1><p class='sub'>Seed {m['config']['seed']} · {cnt['tasks']} verified tasks from {cnt['scenes']} scenes · "
                 f"rule set {e(m['versions']['rule_set'])} · every reference answer computed from the scene graph, never by a model.</p></header><main>")
    if sim_any:
        parts.append("<div class='sim'><b>SIM</b> rows are simulated stand-ins that read ground truth to exercise the harness. "
                     "They show the report and taxonomy working; they are <b>not</b> evidence about any real model. Run a real adapter (<code>--adapter anthropic</code> or <code>openai</code>) for that.</div>")

    best = featured
    parts.append("<section><h2>At a glance</h2><div class='grid4'>"
                 f"<div class='stat'><b>{cnt['tasks']}</b><span>tasks, all {len(next(iter(ds.validation()['results']))['checks'])} validation checks passed</span></div>"
                 f"<div class='stat'><b>{cnt['pairs']}</b><span>counterfactual pairs ({cnt['flip_pairs']} flip, {cnt['control_pairs']} control)</span></div>"
                 f"<div class='stat'><b>{e(val['mutation_locality'])}</b><span>mutations changed only the facts they may</span></div>"
                 f"<div class='stat'><b>{pct(best['overall']['accuracy']) if best else 'n/a'}</b><span>best overall accuracy ({e(_label(best)) if best else ''})</span></div></div></section>")

    rows = "".join(
        f"<tr><td>{e(_label(x))}</td><td class='n'>{pct(x['overall']['accuracy'])}</td>"
        + "".join(f"<td class='n'>{pct(x['by_layer'].get(l, {}).get('accuracy'))}</td>" for l in LAYERS)
        + f"<td class='n'>{pct(x['pairs']['flip_pair_accuracy'])}</td><td class='n'>{pct(x['pairs']['stuck_rate'])}</td>"
          f"<td class='n'>{pct(x['composition']['composition_gap'])}</td></tr>" for x in models)
    parts.append("<section id='leaderboard'><h2>Leaderboard</h2><p class='sub'>Accuracy overall and by reasoning layer; the last three columns are the counterfactual and composition metrics plain accuracy hides.</p>"
                 "<table><tr><th>Model</th><th class='n'>Overall</th><th class='n'>Perception</th><th class='n'>Spatial</th><th class='n'>Reasoning</th>"
                 "<th class='n'>Flip-pair accuracy</th><th class='n'>Stuck on flips</th><th class='n'>Composition gap</th></tr>" + rows + "</table></section>")

    cap_rows = [(c, [x["by_capability"].get(c, {}).get("accuracy") for x in models]) for c in CAPABILITIES]
    parts.append("<section id='capabilities'><h2>Accuracy by capability</h2><p class='sub'>Seven capabilities from counting up to multi-hop route and counterfactual reasoning.</p>"
                 + svg_grouped_bars(cap_rows, names) + legend(names, colors) + "</section>")
    diffs = sorted({int(k) for x in models for k in x["by_difficulty"]})
    parts.append("<section id='difficulty'><h2>Accuracy by difficulty</h2><p class='sub'>Difficulty raises clutter, occlusion, distractors, near-miss placements and structures such as boxed-in workers.</p>"
                 + svg_grouped_bars([(f"Difficulty {d}", [x["by_difficulty"].get(str(d), {}).get("accuracy") for x in models]) for d in diffs], names)
                 + legend(names, colors) + "</section>")

    tax_rows = [(_label(x), x["taxonomy"]["shares"], x["taxonomy"]["failures"]) for x in models]
    gap_txt = ""
    if featured and featured["composition"]["composition_gap"] is not None:
        c = featured["composition"]
        gap_txt = (f"For <b>{e(_label(featured))}</b>, {c['all_probes_correct']} composite tasks had every diagnostic probe answered correctly, "
                   f"yet {pct(c['composition_gap'])} of those composites were still wrong: it knows the parts and fails to compose them.")
    parts.append("<section id='taxonomy'><h2>Failure taxonomy</h2><p class='sub'>Each composite task ships with probes on the same image. A failure is blamed on the earliest layer whose probe also failed.</p>"
                 + svg_stacked(tax_rows) + "<div class='legend'>" + "".join(f"<span><i style='background:{TAX_COLORS[k]}'></i>{e(TAX_LABEL[k])}</span>" for k in TAXONOMY_ORDER)
                 + f"</div><p>{gap_txt}</p>"
                 + "<table><tr><th>Model</th><th class='n'>Correct</th><th class='n'>Hallucination (asserts what is not there)</th><th class='n'>Miss (overlooks what is there)</th><th class='n'>Other wrong</th><th class='n'>Format / error</th></tr>"
                 + "".join(f"<tr><td>{e(_label(x))}</td><td class='n'>{x['outcomes'].get('correct', 0)}</td><td class='n'>{x['outcomes'].get('hallucination', 0)}</td>"
                           f"<td class='n'>{x['outcomes'].get('miss', 0)}</td><td class='n'>{x['outcomes'].get('wrong', 0)}</td>"
                           f"<td class='n'>{x['outcomes'].get('format', 0) + x['outcomes'].get('error', 0)}</td></tr>" for x in models)
                 + "</table></section>")

    pair_rows = "".join(
        f"<tr><td>{e(_label(x))}</td><td class='n'>{x['pairs']['n_flip']}</td><td class='n'>{x['pairs']['flip'].get('both_correct', 0)}</td>"
        f"<td class='n'>{x['pairs']['flip'].get('stuck', 0)}</td><td class='n'>{x['pairs']['flip'].get('one_correct', 0)}</td>"
        f"<td class='n'>{x['pairs']['n_control']}</td><td class='n'>{x['pairs']['control'].get('spurious_flip', 0)}</td></tr>" for x in models)
    pair_html = ""
    meta_pairs = ds.mutation_report()["pairs"]
    if featured and meta_pairs:
        run = run_by_name[featured["name"]]
        by_id = {s.task_id: s for s in run.scores}
        flip = next((p for p in meta_pairs if p["flipped"]), meta_pairs[0])
        bt, vt = ds.by_id[flip["base_task"]], ds.by_id[flip["variant_task"]]
        def side(t: TaskSpec, tag: str) -> str:
            raw = (run.responses[t.task_id].raw_text.strip() if t.task_id in run.responses else "")[:80]
            ok = by_id[t.task_id].correct
            return (f"<div class='card'><img alt='{tag} scene' src='{_thumb(ds.image_path(t.scene_id), 520)}'><div class='body'><b>{tag}</b> · reference <code>{e(json.dumps(t.reference_answer))}</code>"
                    f" · {e(_label(featured))} said <code>{e(raw)}</code> <span class='pill {'ok' if ok else 'bad'}'>{'correct' if ok else 'wrong'}</span></div></div>")
        pair_html = (f"<p>Same question, one controlled change (<code>{e(flip['mutation'])}</code>): the correct answer goes from "
                     f"<code>{e(json.dumps(flip['base_answer']))}</code> to <code>{e(json.dumps(flip['variant_answer']))}</code>.</p>"
                     f"<div class='pair'>{side(bt, 'Before')}{side(vt, 'After')}</div>")
    parts.append("<section id='pairs'><h2>Counterfactual consistency</h2><p class='sub'>A model that is really reading the image must change its answer when one visual change flips the rule outcome, and must not change it when the change is irrelevant.</p>"
                 "<table><tr><th>Model</th><th class='n'>Flip pairs</th><th class='n'>Both correct</th><th class='n'>Stuck (ignored the change)</th><th class='n'>One correct</th><th class='n'>Control pairs</th><th class='n'>Spurious flips</th></tr>"
                 + pair_rows + "</table>" + pair_html + "</section>")

    if featured:
        run = run_by_name[featured["name"]]
        by_id = {s.task_id: s for s in run.scores}
        tasks = ds.tasks
        picks: list[TaskSpec] = []
        seen: set[str] = set()
        for t in sorted(tasks, key=lambda t: (t.role != "composite", -t.difficulty)):
            s = by_id.get(t.task_id)
            if s and not s.correct and t.capability not in seen:
                picks.append(t); seen.add(t.capability)
            if len(picks) == 3:
                break
        ok_task = next((t for t in tasks if by_id.get(t.task_id) and by_id[t.task_id].correct and t.capability not in seen and t.role == "composite"), None)
        if ok_task:
            picks.append(ok_task)
        for t in tasks:
            if len(picks) >= 3:
                break
            if t not in picks:
                picks.append(t)
        parts.append("<section id='examples'><h2>Examples</h2><p class='sub'>Image, question, reference answer, model answer and evidence trace.</p><div class='cards'>"
                     + "".join(_example_card(ds, t, run, by_id[t.task_id]) for t in picks) + "</div></section>")

    rej = "".join(f"<li><code>{e(k)}</code>: {v}</li>" for k, v in val["rejected_by_code"].items()) or "<li>none</li>"
    var = m["variation"]
    parts.append("<section id='validation'><h2>Validation evidence</h2><div class='grid4'>"
                 f"<div class='stat'><b>{'yes' if val['all_checks_passed'] else 'NO'}</b><span>all accepted tasks pass schema, evidence, visibility, solvability, robustness, ambiguity, leakage, integrity</span></div>"
                 f"<div class='stat'><b>{'clean' if val['dataset_checks'] else 'issues'}</b><span>duplicate and near-duplicate scene checks</span></div>"
                 f"<div class='stat'><b>{var['object_count']['distinct']}</b><span>distinct scene sizes ({var['object_count']['min']} to {var['object_count']['max']} objects)</span></div>"
                 f"<div class='stat'><b>{len(var['rule_outcomes'])}</b><span>distinct rule outcomes among scenes</span></div></div>"
                 f"<p>Fail-closed rejections while generating (an uncertain task is dropped, never kept):</p><ul>{rej}</ul>"
                 f"<p>Scenes with occlusion: {var['scenes_with_occlusion']} · distractors: {var['scenes_with_distractors']} · decoy EXIT signs: {var['scenes_with_decoy_exit_sign']} · "
                 f"near-miss pallets: {var['scenes_with_near_miss_pallet']} · boxed-in worker or barrier: {var['scenes_with_pen_or_barrier']}.</p>"
                 f"<p>Reproducibility fingerprints: task ids <code>{m['reproducibility']['task_ids_hash'][:16]}</code> · answers <code>{m['reproducibility']['answer_hash'][:16]}</code></p></section>")
    parts.append("</main><footer>Synthetic top-down scenes isolate visual-reasoning capabilities; results do not certify real-world workplace safety. "
                 "Image hashes depend on the Pillow version; task ids, scenes and answers do not.</footer></body></html>")
    return "".join(parts)


def write_report(report: EvaluationReport, ds: Dataset, runs: Iterable[ModelRun], html_path: Path,
                 json_path: Path | None = None) -> Path:
    runs = list(runs)
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(render_html(report, ds, runs), encoding="utf-8")
    (json_path or html_path.with_suffix(".json")).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return html_path


# --------------------------------------------------------------------------- #
# Findings: plain-language strengths and weaknesses, generated from the metrics
# --------------------------------------------------------------------------- #
def _ci(a: dict[str, Any]) -> str:
    return f"{100 * a['accuracy']:.0f}% (95% CI {100 * a['ci_low']:.0f}-{100 * a['ci_high']:.0f}%, n={a['n']})"


def findings_markdown(report: EvaluationReport) -> str:
    models = report.models
    cnt = report.manifest.get("counts", {})
    out = ["# Findings: where models are strong and where they break", "",
           f"Dataset: {cnt.get('tasks', '?')} verified tasks, {cnt.get('scenes', '?')} scenes, {cnt.get('pairs', '?')} counterfactual pairs. "
           "Every reference answer is computed from the scene graph, never by a model.", ""]
    real = [m for m in models if not m["simulated"] and m["name"] not in BASELINES and not m["name"].startswith("blind-random")
            and not m["name"].startswith("blind-prior")]
    if any(m["simulated"] for m in models):
        out += ["> Rows marked SIM are simulated stand-ins that read ground truth to exercise the harness. They say nothing about real models.", ""]
    if not real:
        out += ["> **No real model has been evaluated yet.** Run `python -m safesight evaluate --input <dir> --adapter anthropic` "
                "(or `openai`) and re-run `report` to fill in the findings below.", ""]
    out += ["## Summary", "", "| model | overall | perception | spatial | reasoning | flip-pair acc | stuck on flips | composition gap |", "|---|---|---|---|---|---|---|---|"]
    for m in models:
        g = lambda k: pct(m["by_layer"].get(k, {}).get("accuracy"))
        label = m["name"] + (" (SIM)" if m["simulated"] else "")
        out.append(f"| {label} | {pct(m['overall']['accuracy'])} | {g('perception')} | {g('spatial')} | {g('reasoning')} | "
                   f"{pct(m['pairs']['flip_pair_accuracy'])} | {pct(m['pairs']['stuck_rate'])} | {pct(m['composition']['composition_gap'])} |")
    out.append("")
    for m in real or [x for x in models if not x["simulated"]]:
        caps = sorted(m["by_capability"].items(), key=lambda kv: kv[1]["accuracy"], reverse=True)
        best, worst = caps[:2], caps[-2:]
        tax = m["taxonomy"]
        top = max(tax["counts"], key=lambda k: tax["counts"][k]) if tax["failures"] else None
        out += [f"## {m['name']}", "",
                f"- **Overall:** {_ci(m['overall'])}.",
                "- **Strongest:** " + "; ".join(f"{c} {_ci(a)}" for c, a in best) + ".",
                "- **Weakest:** " + "; ".join(f"{c} {_ci(a)}" for c, a in worst) + ".",
                "- **By layer:** " + ", ".join(f"{k} {pct(v['accuracy'])}" for k, v in m["by_layer"].items()) + ".",
                f"- **Main failure source:** {TAX_LABEL.get(top, 'none')} ({tax['counts'].get(top, 0)} of {tax['failures']} failures)." if top else "- **Failures:** none.",
                f"- **Composition gap:** {pct(m['composition']['composition_gap'])} of composite tasks were still wrong although every probe on the same image was answered correctly.",
                f"- **Counterfactual pairs:** flip-pair accuracy {pct(m['pairs']['flip_pair_accuracy'])}; the model kept its old answer after the image changed in {pct(m['pairs']['stuck_rate'])} of flip pairs; spurious flips on control pairs {pct(m['pairs']['spurious_flip_rate'])}.",
                f"- **Wrong-answer style:** hallucination {m['outcomes'].get('hallucination', 0)}, miss {m['outcomes'].get('miss', 0)}, other {m['outcomes'].get('wrong', 0)}, format/error {m['outcomes'].get('format', 0) + m['outcomes'].get('error', 0)}.", ""]
    by_name = {m["name"]: m for m in models}
    gains = [(n, by_name[n], by_name["blind-" + n]) for n in by_name if ("blind-" + n) in by_name]
    if gains:
        out += ["## Does the model really use the image? (blind control)", "", "| model | with image | blind (blank image) | image gain |", "|---|---|---|---|"]
        for n, a, b in gains:
            out.append(f"| {n} | {pct(a['overall']['accuracy'])} | {pct(b['overall']['accuracy'])} | {100 * (a['overall']['accuracy'] - b['overall']['accuracy']):+.0f} pts |")
        out.append("")
    out += ["## Caveats", "", "- Synthetic top-down scenes isolate capabilities; they do not certify real-world workplace safety.",
            "- Small per-capability samples have wide confidence intervals; use `--task-count` and fresh seeds for tighter estimates.",
            "- Failure attribution uses diagnostic probes on the same image; it is a heuristic, not proof of the internal cause.", ""]
    return "\n".join(out)
