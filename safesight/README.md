# SafeSight Factory

A neuro-symbolic **visual task factory** for the Innodata AI Hackathon (Track 02). It generates synthetic warehouse-safety images from a scene graph, asks visual questions about them, computes every reference answer with a deterministic rules engine (never a model), and benchmarks multimodal models by capability, difficulty, reasoning depth and **where exactly they fail**.

```
seed ─► scene graph ─► render (PNG + SVG + id-map) ─► questions ─► 8-check validator ─► bundles
          (symbolic)        pixel-exact visibility       + probes      (fail closed)     public/ + hidden/
                                                                                              │
              report.html ◄─ analysis ◄─ scorer ◄─ model runner ◄─ adapter (image + question only)
              dashboard      taxonomy    normalise   cache + log     random | prior | anthropic | openai | sim
```

## Run it (no API key needed)

```bash
pip install -e ".[dev]"          # Pillow, PyYAML (+ pytest, streamlit)
python -m safesight demo         # generate -> validate -> evaluate -> report  (~15 s, 100 tasks)
open artifacts/demo/report.html
python -m safesight dashboard --input artifacts/demo
python -m pytest                 # 147 tests
```

**Docker (how judges run it):**
```bash
docker build -t safesight .
docker run --rm -v "$PWD/out:/out" safesight               # demo -> out/demo/report.html
docker run --rm -v "$PWD/out:/out" safesight mutate --input /out/demo      # validator mutation testing
```
(`--build-arg EXTRAS=dev` adds pytest and Streamlit.)

Separate stages: `generate`, `validate`, `mutate`, `evaluate --adapter ...`, `report` (also writes `findings.md`), `inspect`, `dashboard`.
Blind control: `evaluate --adapter blind:anthropic` sends a blank image with the same prompt; the gap to the normal run is the model's *image gain*.
Real models: set `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` / `OPENAI_BASE_URL`) and run
`python -m safesight evaluate --input artifacts/demo --adapter anthropic --concurrency 4`
(model via `SAFESIGHT_MODEL`; results are cached per adapter + task + prompt version).

## What makes it different

| | Typical entry | SafeSight |
|---|---|---|
| Tasks | count / recognise objects | 7 capabilities up to **multi-hop route planning** and **counterfactual** questions ("if pallet P4 were removed, could W2 reach exit A?") computed symbolically on a mutated graph |
| Failure analysis | one accuracy number | **Diagnostic probe ladder**: each composite task ships probes on the same image; a failure is blamed on *perception → spatial → reasoning*; **composition gap** = wrong although every probe was right |
| Robustness | "the model got it wrong" | **Counterfactual pairs**: one controlled change flips the answer (*flip*) or must not (*control*). Metrics: flip-pair accuracy, **stuck-on-flips**, spurious flips |
| Validity | hope the labels are right | **Fail-closed validator** with pixel-exact visibility from a segmentation id-map, ±8 px decision-margin test, straddle/ambiguity/leakage checks, render integrity |
| Hallucination | – | wrong answers split into **hallucination** (asserts what is not there) vs **miss** |
| Hard cases | – | boxed-in workers (closed pallet pens), barriers, near-miss placements, decoy EXIT signs, occlusion |
| Generalisation | one fixed prompt set | 3 phrasings per question, with a **held-out template split** (`configs/heldout.yaml`) and fresh seeds on demand |

## Judging criteria mapping (organizers' guide)

| Criterion | Evidence |
|---|---|
| Implementation & repeatability | one command (`python -m safesight demo`, or `docker run`), fully offline and deterministic: same seed, same dataset; 147 tests; clean-environment install verified |
| Validity & validation evidence | answers from `rules.py` only; 8 checks per task; **mutation testing** (`mutate`: injected defects, all killed, no honest task rejected); independent pixel-raster and union-find cross-checks; 16 seeds x 100 tasks, 0 invalid |
| Task quality & novelty | 7 question types up to multi-hop routing and counterfactuals; near-miss scenes, boxed-in workers, decoy EXIT signs; counterfactual pairs; probe-ladder failure taxonomy; held-out phrasings |
| Practical impact (Track 2 objective) | warehouse safety: the report shows which safety-relevant capabilities fail first (`findings.md`) |

## Rules (rule set `warehouse_v1`)

* **ZONE_BREACH**: a worker's feet are inside the forklift exclusion zone while at least one forklift is inside it.
* **MISSING_PPE**: a worker lacks a hard hat or a high-visibility vest.
* **BLOCKED_EXIT**: a pallet, cart, forklift or spill overlaps the green dashed clearance area of an exit.
* **Safe route**: a worker can walk to an exit without entering the zone or crossing any obstacle (workers modelled as a 16 px radius; gaps clearly wider than a worker are open, narrower ones closed).

## Validity guarantees

1. **Visibility is measured, not assumed**: a segmentation id-map is rendered from the same primitives as the image; evidence parts must be ≥95 % visible (occlusion is applied only to non-evidence objects).
2. **Decision margin**: every answer must be identical with the geometry grown or shrunk by 8 px. Anything closer is rejected as ambiguous.
3. **No leakage**: prompts are built from `public/<task>/{public_task.json,image.png}` only; adapters never see answers, scene graphs, evidence ids or filenames that reveal them; images carry no metadata.
4. **Reproducible**: same seed ⇒ same scene graphs, task ids and answers (fingerprints in `manifest.json`). Image hashes depend on the Pillow build; ids, scenes and answers do not.

## Honest limits

* *SIM* adapters (`mock`, `sim:*`) read ground truth by design so the harness can run offline; every report labels them as simulated and they are **not** evidence about any real model. The honest baselines are `random` and `prior`. No real frontier model was run while building this repo: bring your own key.
* Synthetic top-down scenes isolate capabilities; they do not certify real-world workplace safety.
* Probe-based attribution is a diagnostic heuristic, not a proof of the internal cause of a failure.

## Layout

```
src/safesight/  domain geometry config rules scene_factory renderer evidence validator
                task_factory dataset mutation_testing adapters runner scorer analysis report dashboard cli
configs/        demo.yaml heldout.yaml          tests/      147 tests (incl. HTTP stub, Streamlit AppTest)
Dockerfile      repeatable run for judges        docs/       TECHNICAL_EXPLANATION.md DEMO_SCRIPT.md VALIDATION_REPORT.md
artifacts/demo  generated dataset + report.html docs/       DEMO_SCRIPT.md  VALIDATION_REPORT.md
```
