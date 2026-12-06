# SafeSight Factory: technical explanation (Track 2)

**Team Strawhat Coders** · Team leader: Tarendra H S

## 1. Problem and practical impact
Vision-language models are being proposed for warehouse and factory safety (a worker inside a forklift zone, a blocked emergency exit, missing PPE). A model that counts objects well but misses spatial relations gives false confidence. SafeSight turns that concern into a measurable, repeatable benchmark: it generates synthetic warehouse scenes with **provably correct** answers, asks visual questions, and reports which capabilities a model can and cannot be trusted with, before any real-world validation.

## 2. Design decisions
| Decision | Why |
|---|---|
| **Symbolic scene graph first, image second** | The image, the question and the answer all derive from one machine-readable graph, so the reference answer is correct by construction and every question has an evidence trace (object ids). |
| **Rules engine as the only source of answers** (`rules.py`, pure functions) | Answers are never produced or checked by a model. Rule set `warehouse_v1`: ZONE_BREACH, MISSING_PPE, BLOCKED_EXIT, safe-route reachability. |
| **Fail-closed validator** (8 checks) | An uncertain task is rejected, never accepted. Visibility is measured from a segmentation id-map rendered from the same primitives as the image; every answer must be unchanged when geometry is grown or shrunk by 8 px (decision margin). |
| **Occlusion only on non-evidence objects** | Evidence must be at least 95 % visible, so occlusion adds clutter without making an answer ambiguous. |
| **Diagnostic probes** | Each composite task (hazard, route, counterfactual) ships with simpler questions about the same image; a failure is attributed to perception, spatial relation or reasoning. |
| **Counterfactual pairs** | One controlled edit flips the answer (flip pair) or must not (control pair); measures whether a model really reads the image. |
| **Offline, deterministic, adapter boundary** | The whole pipeline runs without network access; models are reached only through an adapter that receives the image and the question and nothing else (`public/` directory). |

## 3. Core assumptions
- Workers are modelled as a 16 px-radius disc for routing; gaps clearly wider than a worker are open, narrower gaps are closed (ambiguous gaps are rejected).
- "Inside the zone" means the worker's feet are inside the border; bodies that straddle the border are rejected as ambiguous.
- A zone breach needs a worker *and* a forklift in the zone (an idle zone is not a violation).
- Synthetic top-down scenes isolate visual-reasoning capabilities; they do not certify real-world safety.

## 4. Task variation strategy
Seven independent dimensions vary: object count and layout, PPE attributes and colours, forklift heading and colour, occlusion of non-evidence objects, distractors (carts, signs, **decoy EXIT signs**), rule outcomes (14+ distinct combinations), and question capability and phrasing (3 phrasings per question, with a held-out phrasing split). Difficulty (1 to 4) raises clutter, near-miss placements (workers just outside the zone, pallets just outside an exit's clearance area) and structures such as closed pallet pens that trap a worker. Answer classes are balanced by steering scene and target selection.

## 5. Validation evidence
- 8 checks per task: schema, evidence, visibility, solvability, robustness (margin), ambiguity, leakage, integrity.
- **Mutation testing** (`python -m safesight mutate`): 13 kinds of deliberate defect (wrong answers, occluded evidence, leaked ids or coordinates, boundary-hugging layouts, tampered image, stale relations, ...) are injected into accepted tasks; the validator must reject each for the expected reason. Result on the demo dataset: all mutants killed, no honest task rejected (see `artifacts/demo/validation/MUTATION_TESTING.md`). A test sabotages the validator and confirms mutants then survive, so a 100 % kill rate is meaningful.
- Independent cross-checks of the rules engine (`tests/test_rules.py`): a pixel-raster check of zone and exit rules and a union-find re-implementation of route planning.
- Stress run: 16 seeds x 100 tasks, 0 invalid tasks. Reproducibility: the same seed gives identical task ids, scenes and answers (fingerprints in `manifest.json`).
- Documented manual fixes: **none**. All outputs are produced by the pipeline; nothing is hand-corrected.

## 6. Model choices and evaluation protocol
Adapters: Anthropic Messages API and OpenAI-compatible chat APIs (model chosen by environment variable), plus answer-blind baselines (`random`, `prior`) and a **blind control** (`blind:<adapter>` sends a blank image with the same prompt; the score gap is the image gain). Simulated adapters (`mock`, `sim:*`) read ground truth by design to test the harness and are always labelled SIM. Real results and the models used are written to `findings.md` by `python -m safesight report`.

## 7. Reused components and declared tools
- Libraries: Pillow (rendering), PyYAML (config), Streamlit (dashboard, optional), pytest (tests). No third-party benchmark code or datasets are reused.
- Development tooling: the code, tests and documentation were developed with the help of an AI assistant (Claude, Anthropic) under the team's direction; the team reviewed, ran and is responsible for the result.

## 8. Limitations
Single domain (warehouse safety), flat top-down rendering, rule definitions are our own, probe-based attribution is a heuristic, and small per-capability samples have wide confidence intervals (reported with Wilson intervals).
