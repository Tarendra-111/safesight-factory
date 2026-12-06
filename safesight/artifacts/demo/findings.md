# Findings: where models are strong and where they break

Dataset: 100 verified tasks, 46 scenes, 12 counterfactual pairs. Every reference answer is computed from the scene graph, never by a model.

> Rows marked SIM are simulated stand-ins that read ground truth to exercise the harness. They say nothing about real models.

> **No real model has been evaluated yet.** Run `python -m safesight evaluate --input <dir> --adapter anthropic` (or `openai`) and re-run `report` to fill in the findings below.

## Summary

| model | overall | perception | spatial | reasoning | flip-pair acc | stuck on flips | composition gap |
|---|---|---|---|---|---|---|---|
| prior | 45% | 43% | 46% | 46% | 0% | 100% | 50% |
| random | 44% | 43% | 43% | 46% | 29% | 71% | 60% |
| sim-medium (SIM) | 54% | 71% | 70% | 8% | 29% | 29% | 83% |
| sim-strong (SIM) | 73% | 93% | 76% | 46% | 57% | 14% | 42% |
| sim-weak (SIM) | 39% | 43% | 48% | 19% | 29% | 57% | 67% |

## prior

- **Overall:** 45% (95% CI 36-55%, n=100).
- **Strongest:** counterfactual 80% (95% CI 38-96%, n=5); attribute 58% (95% CI 36-77%, n=19).
- **Weakest:** comparison 22% (95% CI 6-55%, n=9); count_visible 11% (95% CI 2-44%, n=9).
- **By layer:** perception 43%, reasoning 46%, spatial 46%.
- **Main failure source:** Spatial relation (29 of 55 failures).
- **Composition gap:** 50% of composite tasks were still wrong although every probe on the same image was answered correctly.
- **Counterfactual pairs:** flip-pair accuracy 0%; the model kept its old answer after the image changed in 100% of flip pairs; spurious flips on control pairs 0%.
- **Wrong-answer style:** hallucination 38, miss 6, other 11, format/error 0.

## random

- **Overall:** 44% (95% CI 35-54%, n=100).
- **Strongest:** reachability 55% (95% CI 28-79%, n=11); attribute 53% (95% CI 32-73%, n=19).
- **Weakest:** comparison 22% (95% CI 6-55%, n=9); count_visible 22% (95% CI 6-55%, n=9).
- **By layer:** perception 43%, reasoning 46%, spatial 43%.
- **Main failure source:** Spatial relation (29 of 56 failures).
- **Composition gap:** 60% of composite tasks were still wrong although every probe on the same image was answered correctly.
- **Counterfactual pairs:** flip-pair accuracy 29%; the model kept its old answer after the image changed in 71% of flip pairs; spurious flips on control pairs 40%.
- **Wrong-answer style:** hallucination 24, miss 20, other 12, format/error 0.

## Caveats

- Synthetic top-down scenes isolate capabilities; they do not certify real-world workplace safety.
- Small per-capability samples have wide confidence intervals; use `--task-count` and fresh seeds for tighter estimates.
- Failure attribution uses diagnostic probes on the same image; it is a heuristic, not proof of the internal cause.
