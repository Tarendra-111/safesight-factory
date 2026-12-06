"""Answer normalisation and scoring.

Only documented, safe normalisations are applied (whitespace, case, markdown noise, JSON key
order/case, yes/no synonyms, number words). The raw model text is never modified or discarded:
it stays in the response log for audit. Anything that cannot be parsed is ``invalid_format``;
it is never guessed.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .domain import LABELS, ModelResponse, ScoreResult, TaskSpec
from .rules import VIOLATION_CODES

_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_TRUE = {"yes", "true", "yeah", "yep"}
_FALSE = {"no", "false", "nope"}
WRONG_REASON = {
    "count_visible": "wrong_count", "attribute": "wrong_attribute", "relation": "wrong_relation",
    "comparison": "wrong_comparison", "hazard_rule": "wrong_hazard", "reachability": "wrong_reachability",
    "counterfactual": "wrong_counterfactual",
}
REASON_CODES = ("correct", "invalid_format", "model_error", "missing_response", "missed_hazard", "false_alarm",
                "wrong_violation_set") + tuple(WRONG_REASON.values())


def _clean(text: str) -> str:
    return re.sub(r"[*_`#]+", "", text.strip())


def normalize_integer(text: str) -> int | None:
    t = _clean(text).lower()
    m = re.fullmatch(r"\W*(-?\d+)\W*", t)
    if m:
        return int(m.group(1))
    m = re.search(r"(?:final answer|answer|total)\s*(?:is|:|=)?\s*(-?\d+)", t)
    if m:
        return int(m.group(1))
    nums = re.findall(r"(?<![\w.])-?\d+(?![\w.])", t)
    if nums:
        return int(nums[-1])
    words = [w for w in re.findall(r"[a-z]+", t) if w in _NUM_WORDS]
    return _NUM_WORDS[words[-1]] if words else None


def normalize_boolean(text: str) -> bool | None:
    t = _clean(text).lower()
    toks = re.findall(r"[a-z']+", t)
    if not toks:
        return None
    if toks[0] in _TRUE:
        return True
    if toks[0] in _FALSE:
        return False
    m = re.search(r"(?:final answer|answer|conclusion)\s*(?:is|:|-)?\s*(yes|no|true|false)\b", t)
    if m:
        return m.group(1) in _TRUE
    found = [w for w in toks if w in _TRUE or w in _FALSE]
    return (found[-1] in _TRUE) if found else None


def normalize_label(text: str) -> str | None:
    t = _clean(text)
    up = t.upper().strip(" .!\"'\n\t")
    if up in LABELS:
        return up
    if up in ("NONE", "NO EXIT", "NEITHER EXIT"):
        return "NEITHER"
    if re.fullmatch(r"(?:EXITS?\s+)?A\s*(?:AND|&|,)\s*B", up) or re.fullmatch(r"(?:EXITS?\s+)?B\s*(?:AND|&|,)\s*A", up):
        return "BOTH"
    hits: list[tuple[int, str]] = []
    for m in re.finditer(r"\b(both|neither|none)\b", t, re.I):
        hits.append((m.start(), "BOTH" if m.group(1).lower() == "both" else "NEITHER"))
    for m in re.finditer(r"\bexits?\s+([AB])\b(?:\s*(?:and|&|,)\s*(?:exit\s+)?([AB])\b)?", t, re.I):
        letters = {g.upper() for g in m.groups() if g}
        if all(g in ("A", "B") or g.upper() in ("A", "B") for g in m.groups() if g):
            hits.append((m.start(), "BOTH" if len(letters) == 2 else letters.pop()))
    m = re.search(r"(?:final answer|answer|conclusion)\s*(?:is|:|-)?\s*\"?(BOTH|NEITHER|NONE|A|B)\b", t, re.I)
    if m:
        hits.append((10 ** 6, "NEITHER" if m.group(1).upper() == "NONE" else m.group(1).upper()))
    last = [ln for ln in t.splitlines() if ln.strip()]
    if last:
        m = re.fullmatch(r"\W*([AB])\W*", last[-1])
        if m:
            hits.append((10 ** 6 + 1, m.group(1)))
    return max(hits)[1] if hits else None


def extract_json(text: str) -> dict[str, Any] | None:
    t = text.strip()
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", t):
        try:
            obj, _ = decoder.raw_decode(t[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _as_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
    return None


def normalize_json(text: str) -> dict[str, Any] | None:
    obj = extract_json(text)
    if obj is None:
        return None
    keys = {str(k).lower(): v for k, v in obj.items()}
    if "unsafe" not in keys:
        return None
    unsafe = _as_bool(keys["unsafe"])
    if unsafe is None:
        return None
    v = keys.get("violations", keys.get("violated", []))
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return None
    codes = sorted({str(x).strip().upper().replace(" ", "_").replace("-", "_") for x in v})
    return {"unsafe": unsafe, "violations": codes}


def normalize_answer(answer_type: str, raw_text: str) -> Any:
    if answer_type == "integer":
        return normalize_integer(raw_text)
    if answer_type == "boolean":
        return normalize_boolean(raw_text)
    if answer_type == "label":
        return normalize_label(raw_text)
    if answer_type == "json":
        return normalize_json(raw_text)
    raise ValueError(f"unknown answer type {answer_type!r}")


def _equal(answer_type: str, a: Any, b: Any) -> bool:
    if answer_type == "integer":
        return isinstance(a, int) and not isinstance(a, bool) and a == b
    if answer_type == "boolean":
        return isinstance(a, bool) and a is b
    return a == b


def score_response(task: TaskSpec, response: ModelResponse) -> ScoreResult:
    if response.error:
        return ScoreResult(task.task_id, False, 0.0, "model_error", None)
    norm = normalize_answer(task.answer_type, response.raw_text)
    if norm is None:
        return ScoreResult(task.task_id, False, 0.0, "invalid_format", None)
    ref = task.reference_answer
    if _equal(task.answer_type, norm, ref):
        return ScoreResult(task.task_id, True, 1.0, "correct", norm)
    if task.answer_type == "json":
        union = set(norm["violations"]) | set(ref["violations"])
        jac = 1.0 if not union else len(set(norm["violations"]) & set(ref["violations"])) / len(union)
        partial = round(0.5 * (norm["unsafe"] == ref["unsafe"]) + 0.5 * jac, 4)
        if ref["unsafe"] and not norm["unsafe"]:
            reason = "missed_hazard"
        elif not ref["unsafe"] and norm["unsafe"]:
            reason = "false_alarm"
        else:
            reason = "wrong_violation_set"
        return ScoreResult(task.task_id, False, partial, reason, norm, reason)
    direction = None
    if task.answer_type == "boolean":
        direction = "false_positive" if norm else "false_negative"
    elif task.answer_type == "integer":
        direction = "over_count" if norm > ref else "under_count"
    return ScoreResult(task.task_id, False, 0.0, WRONG_REASON[task.capability], norm, direction)


def score_all(tasks: list[TaskSpec], responses: dict[str, ModelResponse]) -> list[ScoreResult]:
    out = []
    for t in tasks:
        r = responses.get(t.task_id)
        out.append(score_response(t, r) if r is not None else ScoreResult(t.task_id, False, 0.0, "missing_response", None))
    return out
