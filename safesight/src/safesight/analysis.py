"""Metrics beyond plain accuracy.

* **Failure taxonomy** - every failed composite task is attributed to the *earliest* layer whose
  diagnostic probe (same image) the model also failed: perception, then spatial; if every probe
  was answered correctly the failure is a *reasoning* failure ("knows the parts, fails the whole").
* **Composition gap** - accuracy on composite tasks when all of their probes were right.
* **Counterfactual consistency** - on flip pairs the model must change its answer exactly when the
  image changes the rule outcome; on control pairs it must not.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

from .domain import ModelResponse, ScoreResult, TaskSpec

LAYERS = ("perception", "spatial", "reasoning")
TAXONOMY_ORDER = ("perception", "spatial", "reasoning", "unattributed", "format", "error")


@dataclass
class ModelRun:
    name: str
    simulated: bool
    scores: list[ScoreResult]
    responses: dict[str, ModelResponse] = field(default_factory=dict)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def accuracy(scores: list[ScoreResult]) -> dict[str, Any]:
    n = len(scores)
    k = sum(1 for s in scores if s.correct)
    lo, hi = wilson(k, n)
    return {"n": n, "correct": k, "accuracy": (k / n) if n else 0.0, "ci_low": lo, "ci_high": hi,
            "partial": (sum(s.partial for s in scores) / n) if n else 0.0}


def slice_by(tasks: list[TaskSpec], by_id: dict[str, ScoreResult], key: Callable[[TaskSpec], Any]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[ScoreResult]] = defaultdict(list)
    for t in tasks:
        if t.task_id in by_id:
            groups[str(key(t))].append(by_id[t.task_id])
    return {k: accuracy(v) for k, v in sorted(groups.items())}


def _failure_category(task: TaskSpec, score: ScoreResult, by_task: dict[str, TaskSpec],
                      by_id: dict[str, ScoreResult]) -> str:
    if score.reason_code in ("invalid_format",):
        return "format"
    if score.reason_code in ("model_error", "missing_response"):
        return "error"
    if task.role == "composite":
        probes = [by_task[p] for p in task.probe_ids if p in by_task and p in by_id]
        if not probes:
            return "unattributed"
        failed = [p for p in probes if not by_id[p.task_id].correct]
        if any(p.layer == "perception" for p in failed):
            return "perception"
        if any(p.layer == "spatial" for p in failed):
            return "spatial"
        return "reasoning"
    if task.layer in ("perception", "spatial"):
        return task.layer
    return "unattributed"            # a composite-capability task without probes (e.g. a pair member)


def taxonomy(tasks: list[TaskSpec], by_id: dict[str, ScoreResult]) -> dict[str, Any]:
    by_task = {t.task_id: t for t in tasks}
    counts: Counter[str] = Counter()
    for t in tasks:
        s = by_id.get(t.task_id)
        if s is not None and not s.correct:
            counts[_failure_category(t, s, by_task, by_id)] += 1
    failures = sum(counts.values())
    return {"failures": failures, "counts": {k: counts.get(k, 0) for k in TAXONOMY_ORDER},
            "shares": {k: (counts.get(k, 0) / failures if failures else 0.0) for k in TAXONOMY_ORDER}}


def composition(tasks: list[TaskSpec], by_id: dict[str, ScoreResult]) -> dict[str, Any]:
    by_task = {t.task_id: t for t in tasks}
    comps = [t for t in tasks if t.role == "composite" and t.task_id in by_id]
    with_probes = [t for t in comps if any(p in by_id for p in t.probe_ids)]
    clean = [t for t in with_probes if all(by_id[p].correct for p in t.probe_ids if p in by_id)]
    clean_right = [t for t in clean if by_id[t.task_id].correct]
    failed = [t for t in with_probes if not by_id[t.task_id].correct]
    failed_clean = [t for t in failed if all(by_id[p].correct for p in t.probe_ids if p in by_id)]
    _ = by_task
    return {
        "composites": len(comps), "with_probes": len(with_probes), "all_probes_correct": len(clean),
        "accuracy_given_all_probes_correct": (len(clean_right) / len(clean)) if clean else None,
        "failures_with_all_probes_correct": len(failed_clean),
        "composition_gap": (1 - len(clean_right) / len(clean)) if clean else None,
    }


def pair_outcomes(tasks: list[TaskSpec], by_id: dict[str, ScoreResult]) -> dict[str, Any]:
    groups: dict[str, dict[str, TaskSpec]] = defaultdict(dict)
    for t in tasks:
        if t.counterfactual_group:
            groups[t.counterfactual_group]["base" if t.pair_role == "base" else "variant"] = t
    flip: Counter[str] = Counter()
    ctrl: Counter[str] = Counter()
    details = []
    for gid, g in sorted(groups.items()):
        if "base" not in g or "variant" not in g:
            continue
        b, v = g["base"], g["variant"]
        sb, sv = by_id.get(b.task_id), by_id.get(v.task_id)
        if sb is None or sv is None:
            continue
        same = sb.normalized_answer is not None and sb.normalized_answer == sv.normalized_answer
        if v.pair_role == "flip":
            if sb.correct and sv.correct:
                outcome = "both_correct"
            elif same:
                outcome = "stuck"
            elif sb.correct or sv.correct:
                outcome = "one_correct"
            else:
                outcome = "both_wrong_changed"
            flip[outcome] += 1
        else:
            if sb.correct and sv.correct:
                outcome = "consistent_correct"
            elif not same and sb.normalized_answer is not None and sv.normalized_answer is not None:
                outcome = "spurious_flip"
            elif same:
                outcome = "consistent_wrong"
            else:
                outcome = "one_wrong"
            ctrl[outcome] += 1
        details.append({"group": gid, "kind": v.pair_role, "capability": b.capability, "outcome": outcome})
    nf, nc = sum(flip.values()), sum(ctrl.values())
    return {
        "flip": dict(flip), "control": dict(ctrl), "n_flip": nf, "n_control": nc,
        "flip_pair_accuracy": (flip["both_correct"] / nf) if nf else None,
        "stuck_rate": (flip["stuck"] / nf) if nf else None,
        "control_pair_accuracy": (ctrl["consistent_correct"] / nc) if nc else None,
        "spurious_flip_rate": (ctrl["spurious_flip"] / nc) if nc else None,
        "details": details,
    }


def outcome_kind(score: ScoreResult) -> str:
    """correct | hallucination (asserts what is not there) | miss (fails to see what is) | wrong | format | error."""
    if score.correct:
        return "correct"
    if score.direction in ("false_positive", "over_count", "false_alarm"):
        return "hallucination"
    if score.direction in ("false_negative", "under_count", "missed_hazard"):
        return "miss"
    if score.reason_code == "invalid_format":
        return "format"
    if score.reason_code in ("model_error", "missing_response"):
        return "error"
    return "wrong"


def analyze_model(tasks: list[TaskSpec], run: ModelRun) -> dict[str, Any]:
    by_id = {s.task_id: s for s in run.scores}
    reasons = Counter(s.reason_code for s in run.scores)
    directions = Counter(s.direction for s in run.scores if s.direction)
    return {
        "name": run.name, "simulated": run.simulated, "overall": accuracy(run.scores),
        "by_capability": slice_by(tasks, by_id, lambda t: t.capability),
        "by_difficulty": slice_by(tasks, by_id, lambda t: t.difficulty),
        "by_layer": slice_by(tasks, by_id, lambda t: t.layer),
        "by_hops": slice_by(tasks, by_id, lambda t: t.hops),
        "by_answer_type": slice_by(tasks, by_id, lambda t: t.answer_type),
        "by_template": slice_by(tasks, by_id, lambda t: t.template_id),
        "taxonomy": taxonomy(tasks, by_id), "composition": composition(tasks, by_id),
        "pairs": pair_outcomes(tasks, by_id),
        "outcomes": dict(sorted(Counter(outcome_kind(x) for x in run.scores).items())),
        "reason_codes": dict(sorted(reasons.items())), "error_directions": dict(sorted(directions.items())),
    }
