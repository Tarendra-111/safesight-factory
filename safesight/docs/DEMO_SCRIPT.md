# 5-minute demo script

**Pitch line:** *"Most visual benchmarks check whether a model can see. SafeSight checks whether it can reason about what it sees, and tells you exactly where it breaks."*

| min | command / screen | say |
|---|---|---|
| 0:00 | `python -m safesight demo` | One command: 100 tasks generated, 8-check validated, 5 models evaluated, report written (~15 s). |
| 0:45 | open `artifacts/demo/report.html`, *At a glance* | Every answer comes from a scene graph + rules engine. No model ever grades anything. |
| 1:30 | `python -m safesight inspect --input artifacts/demo` → `inspect_pair.png` | **Generate → validate → evaluate → inspect the counterfactual.** Same question, one visual change, correct answer flips. |
| 2:15 | report → *Counterfactual consistency* | "Stuck on flips" = the model ignored the image change. This is what accuracy hides. |
| 3:00 | report → *Failure taxonomy* | Each composite task ships diagnostic probes on the same image, so a failure is blamed on perception, spatial relation, or reasoning. |
| 3:45 | `python -m safesight dashboard --input artifacts/demo` → *Task explorer* | Toggle evidence overlay; filter to *hallucination* vs *miss*; open a probe ladder. |
| 4:00 | `python -m safesight mutate --input artifacts/demo` | Mutation testing: we inject 13 kinds of deliberate defect into accepted tasks and the validator rejects every one for the right reason; honest tasks are never rejected. |
| 4:30 | `python -m safesight validate --input artifacts/demo` | Fail-closed: occluded, low-margin or leaky tasks never enter. 1,600 tasks across 16 seeds, 0 invalid. |
| 4:50 | `ANTHROPIC_API_KEY=... python -m safesight evaluate --input artifacts/demo --adapter anthropic` then `report` | Swap in any real model with one flag; `findings.md` summarises its strengths and weaknesses, and `blind:` shows how much it really uses the image. |

**Say out loud:** rows marked *SIM* are simulated stand-ins that read ground truth to exercise the harness; they are not evidence about a real model.

**Deliberately wrong response marked wrong for the right reason:** `python -m safesight evaluate --input artifacts/demo --adapter sim:weak`, then open any red card: reason code `false_alarm`, `missed_hazard`, `wrong_violation_set`, `over_count`, ...
