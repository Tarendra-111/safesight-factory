"""Interactive dashboard (Streamlit). Launch: ``safesight dashboard --input artifacts/demo``."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Hosting services (Streamlit Community Cloud, Spaces) run this file directly without installing the
# package, so make `import safesight` work from the repository's src/ folder.
_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd
import streamlit as st
from PIL import Image

from safesight import renderer
from safesight.analysis import TAXONOMY_ORDER, outcome_kind
from safesight.cli import load_runs
from safesight.dataset import Dataset
from safesight.report import BASELINES, build_report

def _stretch() -> dict:
    """Streamlit renamed use_container_width -> width='stretch'; support both."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
    except ValueError:
        return {"use_container_width": True}
    return {"width": "stretch"} if (major, minor) >= (1, 50) else {"use_container_width": True}


STRETCH = _stretch()


def bars(df, stacked: bool = False) -> None:
    """Grouped (side-by-side) bars by default: accuracies must never be stacked on top of each other."""
    try:
        st.bar_chart(df, stack=stacked)
    except TypeError:                                   # very old Streamlit without the stack option
        st.bar_chart(df)
st.set_page_config(page_title="SafeSight Factory", page_icon=":construction:", layout="wide")


def _root() -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input", default=None)
    known, _ = parser.parse_known_args(sys.argv[1:])
    if os.environ.get("SAFESIGHT_DIR") or known.input:
        return os.environ.get("SAFESIGHT_DIR") or known.input
    here = Path("artifacts/demo")
    return str(here if here.exists() else Path(__file__).resolve().parents[2] / "artifacts" / "demo")


@st.cache_resource(show_spinner=False)
def load(root: str):
    ds = Dataset.load(root)
    runs = load_runs(ds)
    return ds, runs, build_report(runs, ds.tasks, ds.manifest) if runs else None


def label(name: str, sim: bool) -> str:
    return f"{name} (SIM)" if sim else name


root = st.sidebar.text_input("Dataset folder", _root())
try:
    ds, runs, report = load(root)
except Exception as exc:                                   # noqa: BLE001
    st.error(f"Could not load a SafeSight dataset from `{root}`: {exc}")
    st.stop()

st.title("SafeSight Factory")
st.caption(f"Seed {ds.manifest['config']['seed']} · {len(ds.tasks)} verified tasks · every answer computed from the scene graph, never by a model")
if not runs:
    st.info("No model results yet. Run `safesight evaluate --input <folder> --adapter random` and reload.")
if any(r.simulated for r in runs):
    st.warning("Rows marked (SIM) are simulated stand-ins that read ground truth to exercise the harness. They are not evidence about a real model.")

names = [label(r.name, r.simulated) for r in runs]
chosen = st.sidebar.multiselect("Models", names, default=names)
runs_shown = [r for r, n in zip(runs, names) if n in chosen]
models = {m["name"]: m for m in (report.models if report else [])}

tab_board, tab_tax, tab_explore, tab_pairs, tab_valid = st.tabs(
    ["Leaderboard", "Failure taxonomy", "Task explorer", "Counterfactual pairs", "Validation"])

with tab_board:
    if runs_shown:
        rows = []
        for r in runs_shown:
            m = models[r.name]
            rows.append({"model": label(r.name, r.simulated), "overall": m["overall"]["accuracy"],
                         **{k: m["by_layer"].get(k, {}).get("accuracy") for k in ("perception", "spatial", "reasoning")},
                         "flip-pair acc": m["pairs"]["flip_pair_accuracy"], "stuck on flips": m["pairs"]["stuck_rate"],
                         "composition gap": m["composition"]["composition_gap"]})
        st.dataframe(pd.DataFrame(rows).set_index("model").style.format("{:.0%}", na_rep="n/a"), **STRETCH)
        cap = pd.DataFrame({label(r.name, r.simulated): {c: 100 * v["accuracy"] for c, v in models[r.name]["by_capability"].items()} for r in runs_shown})
        st.subheader("Accuracy by capability (%)")
        bars(cap)
        diff = pd.DataFrame({label(r.name, r.simulated): {f"difficulty {k}": 100 * v["accuracy"] for k, v in models[r.name]["by_difficulty"].items()} for r in runs_shown})
        st.subheader("Accuracy by difficulty (%)")
        bars(diff)

with tab_tax:
    st.write("Each composite task has probes on the same image. A failure is blamed on the earliest layer whose probe also failed.")
    if runs_shown:
        tax = pd.DataFrame({label(r.name, r.simulated): models[r.name]["taxonomy"]["counts"] for r in runs_shown}).T[list(TAXONOMY_ORDER)]
        bars(tax, stacked=True)
        st.subheader("Correct vs hallucination vs miss")
        st.dataframe(pd.DataFrame({label(r.name, r.simulated): models[r.name]["outcomes"] for r in runs_shown}).T.fillna(0).astype(int))
        for r in runs_shown:
            c = models[r.name]["composition"]
            if c["composition_gap"] is not None:
                st.metric(f"{label(r.name, r.simulated)}: composition gap", f"{100 * c['composition_gap']:.0f}%",
                          help="Share of composite tasks answered wrong although every probe on the same image was right.")

with tab_explore:
    c1, c2, c3 = st.columns(3)
    caps = c1.multiselect("Capability", sorted({t.capability for t in ds.tasks}))
    diffs = c2.multiselect("Difficulty", sorted({t.difficulty for t in ds.tasks}))
    kinds = c3.multiselect("Outcome", ["correct", "hallucination", "miss", "wrong", "format", "error"])
    run = runs_shown[0] if runs_shown else None
    if len(runs_shown) > 1:
        pick = st.selectbox("Model", [label(r.name, r.simulated) for r in runs_shown])
        run = next(r for r in runs_shown if label(r.name, r.simulated) == pick)
    by_id = {s.task_id: s for s in run.scores} if run else {}
    rows = []
    for t in ds.tasks:
        s = by_id.get(t.task_id)
        kind = outcome_kind(s) if s else "n/a"
        if (caps and t.capability not in caps) or (diffs and t.difficulty not in diffs) or (kinds and kind not in kinds):
            continue
        rows.append({"task": t.task_id, "capability": t.capability, "role": t.role, "difficulty": t.difficulty, "hops": t.hops, "outcome": kind})
    st.caption(f"{len(rows)} tasks match")
    if rows:
        table = pd.DataFrame(rows).set_index("task")
        sel = st.selectbox("Open a task", list(table.index))
        st.dataframe(table, **STRETCH, height=220)
        t = ds.by_id[sel]
        scene = ds.scene(t.scene_id)
        left, right = st.columns([3, 2])
        img = Image.open(ds.image_path(t.scene_id)).convert("RGB")
        show = left.toggle("Highlight evidence objects", value=False)
        left.image(renderer.overlay_evidence(img, scene, t.evidence_object_ids) if show else img, **STRETCH)
        right.markdown(f"**{t.capability}** · difficulty {t.difficulty} · {t.hops} hop(s) · layer *{t.layer}* · role *{t.role}*")
        right.write(t.question)
        right.markdown(f"Reference answer: `{json.dumps(t.reference_answer)}`")
        if run and t.task_id in run.responses:
            s = by_id[t.task_id]
            right.markdown(f"{label(run.name, run.simulated)} said: `{run.responses[t.task_id].raw_text.strip()[:200]}` → **{s.reason_code}**")
        right.markdown(f"Evidence objects: `{', '.join(t.evidence_object_ids) or 'none'}`")
        v = next((x for x in ds.validation()["results"] if x["task_id"] == t.task_id), None)
        if v:
            right.write({k: ("pass" if ok else "FAIL") for k, ok in v["checks"].items()})
        if t.probe_ids:
            st.subheader("Diagnostic ladder (probes on the same image)")
            ladder = []
            for pid in t.probe_ids:
                p = ds.by_id[pid]
                ps = by_id.get(pid)
                ladder.append({"layer": p.layer, "probe": p.question.split(". ")[-2] if ". " in p.question else p.question,
                               "reference": json.dumps(p.reference_answer), "model": outcome_kind(ps) if ps else "n/a"})
            st.dataframe(pd.DataFrame(ladder), **STRETCH)

with tab_pairs:
    pairs = ds.mutation_report()["pairs"]
    if not pairs:
        st.info("This dataset has no counterfactual pairs.")
    else:
        sel = st.selectbox("Pair", [f"{p['group']} · {p['capability']} · {p['mutation']} · {'FLIP' if p['flipped'] else 'control'}" for p in pairs])
        p = pairs[[f"{x['group']} · {x['capability']} · {x['mutation']} · {'FLIP' if x['flipped'] else 'control'}" for x in pairs].index(sel)]
        bt, vt = ds.by_id[p["base_task"]], ds.by_id[p["variant_task"]]
        st.write(bt.question)
        a, b = st.columns(2)
        for col, t, tag in ((a, bt, "Before"), (b, vt, "After")):
            col.image(str(ds.image_path(t.scene_id)), caption=f"{tag}: reference {json.dumps(t.reference_answer)}", **STRETCH)
            for r in runs_shown:
                sc = next((x for x in r.scores if x.task_id == t.task_id), None)
                if sc:
                    col.caption(f"{label(r.name, r.simulated)} → {sc.reason_code}")
        st.caption(f"Facts changed by this one edit: {p['facts_changed']}")

with tab_valid:
    m = ds.manifest
    st.json({"counts": m["counts"], "validation": m["validation"], "reproducibility": m["reproducibility"]})
    st.subheader("Mutation locality sweep")
    sweep = ds.mutation_report()["sweep"]["per_mutation"]
    st.dataframe(pd.DataFrame(sweep).T)
    st.subheader("Variation dimensions exercised")
    st.json(m["variation"])
    st.subheader("Answer balance (by capability / subtype)")
    st.json(m["distribution"]["answers_by_group"])
