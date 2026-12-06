"""Model runner: feeds public bundles to an adapter, logs everything, caches by (adapter, task, prompt version)."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable

from . import scorer
from .adapters import VisionModelAdapter
from .dataset import Dataset, build_model_prompt
from .domain import PROMPT_VERSION, ModelResponse, ScoreResult


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in name)


def results_path(root: Path, adapter_name: str) -> Path:
    return Path(root) / "results" / f"{_safe_name(adapter_name)}.jsonl"


def load_responses(path: Path) -> dict[str, ModelResponse]:
    out: dict[str, ModelResponse] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("prompt_version") == PROMPT_VERSION:
                    out[row["task_id"]] = ModelResponse.from_dict(row)
    return out


def run_adapter(adapter: VisionModelAdapter, dataset: Dataset, *, concurrency: int = 1, force: bool = False,
                limit: int | None = None, progress: Callable[[int, int], None] | None = None
                ) -> tuple[list[ModelResponse], list[ScoreResult]]:
    path = results_path(dataset.root, adapter.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = {} if force else {k: v for k, v in load_responses(path).items() if v.error is None}
    tasks = dataset.tasks[:limit] if limit else dataset.tasks
    lock = threading.Lock()
    done = [0]

    def one(task_id: str) -> ModelResponse:
        if task_id in cache:
            return cache[task_id]
        image_path, prompt = build_model_prompt(dataset.public_dir(task_id))
        r = adapter.answer(image_path, prompt)
        norm = None if r.error else scorer.normalize_answer(dataset.by_id[task_id].answer_type, r.raw_text)
        r = replace(r, task_id=task_id, normalized_answer=norm)
        with lock:
            done[0] += 1
            if progress:
                progress(done[0], len(tasks))
        return r

    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            responses = list(pool.map(one, [t.task_id for t in tasks]))
    else:
        responses = [one(t.task_id) for t in tasks]
    with open(path, "w", encoding="utf-8") as fh:
        for r in responses:
            row = r.to_dict()
            row.update({"adapter": adapter.name, "prompt_version": PROMPT_VERSION,
                        "simulated": bool(getattr(adapter, "simulated", False))})
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    scores = scorer.score_all(tasks, {r.task_id: r for r in responses})
    (path.parent / f"{_safe_name(adapter.name)}_scores.json").write_text(
        json.dumps({"adapter": adapter.name, "simulated": bool(getattr(adapter, "simulated", False)),
                    "scores": [s.to_dict() for s in scores]}, indent=1), encoding="utf-8")
    return responses, scores
