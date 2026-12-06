"""Model adapters: the only place a model (or a stand-in) is ever called.

An adapter receives an image path and a prompt string. It never receives the reference answer,
the scene graph, evidence ids, or any bundle file other than the image. Credentials come from
environment variables and are redacted from every logged error.

Honest baselines (``random``, ``prior``) are real, answer-blind models. ``mock`` and ``sim:*``
are *simulated* stand-ins that read ground truth by design so the harness, scorer and
dashboard can be exercised offline; every report labels them as simulated, never as evidence
about a real model.
"""
from __future__ import annotations

import base64
import json
import os
import random
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol

from .domain import ModelResponse, TaskSpec, derive_seed
from .rules import VIOLATION_CODES


class AdapterConfigError(RuntimeError):
    """Missing credentials or invalid adapter name."""


class VisionModelAdapter(Protocol):
    name: str
    simulated: bool

    def answer(self, image_path: Path, question: str) -> ModelResponse: ...


def infer_answer_space(prompt: str) -> str:
    if '"unsafe"' in prompt:
        return "json"
    if "BOTH" in prompt and "NEITHER" in prompt:
        return "label"
    if re.search(r"\byes\b", prompt, re.I) and re.search(r"\bno\b", prompt, re.I):
        return "boolean"
    return "integer"


def _resp(text: str, started: float, error: str | None = None) -> ModelResponse:
    return ModelResponse("", text, None, int((time.time() - started) * 1000), error)


def redact(text: str, secrets: list[str] | None = None) -> str:
    out = text
    for s in (secrets or []):
        if s and len(s) >= 8:                      # never mangle ordinary words with a trivially short "secret"
            out = out.replace(s, "[REDACTED]")
    return re.sub(r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+\S+)", "[REDACTED]", out)


# --------------------------------------------------------------------------- #
# Answer-blind baselines
# --------------------------------------------------------------------------- #
class RandomAdapter:
    name = "random"
    simulated = False

    def __init__(self, seed: int = 0):
        self.seed = seed

    def answer(self, image_path: Path, question: str) -> ModelResponse:
        t0 = time.time()
        rng = random.Random(derive_seed("random", self.seed, question, Path(image_path).parent.name))
        space = infer_answer_space(question)
        if space == "integer":
            text = str(rng.randint(0, 6))
        elif space == "boolean":
            text = rng.choice(["yes", "no"])
        elif space == "label":
            text = rng.choice(["A", "B", "BOTH", "NEITHER"])
        else:
            unsafe = rng.random() < 0.5
            codes = sorted(rng.sample(list(VIOLATION_CODES), rng.randint(1, 3))) if unsafe else []
            text = json.dumps({"unsafe": unsafe, "violations": codes})
        return _resp(text, t0)


class PriorAdapter:
    """Always gives the most common-looking answer; a text-only prior with no vision."""
    name = "prior"
    simulated = False

    def answer(self, image_path: Path, question: str) -> ModelResponse:
        t0 = time.time()
        text = {"integer": "2", "boolean": "yes", "label": "BOTH",
                "json": '{"unsafe": true, "violations": ["BLOCKED_EXIT"]}'}[infer_answer_space(question)]
        return _resp(text, t0)


# --------------------------------------------------------------------------- #
# Simulated stand-ins (read ground truth by design; reports label them SIMULATED)
# --------------------------------------------------------------------------- #
def format_truth(answer: Any) -> str:
    if isinstance(answer, bool):
        return "yes" if answer else "no"
    if isinstance(answer, dict):
        return json.dumps(answer)
    return str(answer)


SIM_PROFILES: dict[str, dict[str, float]] = {
    "strong": {"count_visible": .95, "attribute": .95, "relation": .88, "comparison": .85,
               "hazard_rule": .62, "reachability": .55, "counterfactual": .48},
    "medium": {"count_visible": .85, "attribute": .85, "relation": .72, "comparison": .65,
               "hazard_rule": .38, "reachability": .38, "counterfactual": .30},
    "weak": {"count_visible": .60, "attribute": .62, "relation": .52, "comparison": .45,
             "hazard_rule": .15, "reachability": .22, "counterfactual": .20},
}


def corrupt(task: TaskSpec, rng: random.Random) -> Any:
    a = task.reference_answer
    if isinstance(a, bool):
        return not a
    if isinstance(a, int):
        return max(0, a + rng.choice([-1, 1])) if a > 0 else 1
    if isinstance(a, str):
        return rng.choice([x for x in ("A", "B", "BOTH", "NEITHER") if x != a])
    codes = list(a["violations"])
    if rng.random() < 0.5 or not codes:
        codes = sorted(set(codes) ^ {rng.choice(list(VIOLATION_CODES))})
    else:
        codes = codes[:-1]
    return {"unsafe": bool(codes), "violations": codes}


class _TruthAdapter:
    simulated = True
    needs_truth = True

    def __init__(self, tasks: dict[str, TaskSpec]):
        self.tasks = tasks

    def _task(self, image_path: Path) -> TaskSpec:
        return self.tasks[Path(image_path).parent.name]      # bundle directory name == task id


class OracleAdapter(_TruthAdapter):
    name = "mock-oracle"

    def answer(self, image_path: Path, question: str) -> ModelResponse:
        t0 = time.time()
        return _resp(format_truth(self._task(image_path).reference_answer), t0)


class SimulatedAdapter(_TruthAdapter):
    def __init__(self, tasks: dict[str, TaskSpec], profile: str = "medium", seed: int = 0):
        super().__init__(tasks)
        if profile not in SIM_PROFILES:
            raise AdapterConfigError(f"unknown simulation profile {profile!r}; choose from {sorted(SIM_PROFILES)}")
        self.profile, self.seed = profile, seed
        self.name = f"sim-{profile}"

    def answer(self, image_path: Path, question: str) -> ModelResponse:
        t0 = time.time()
        task = self._task(image_path)
        rng = random.Random(derive_seed("sim", self.profile, self.seed, task.task_id))
        p = max(0.05, SIM_PROFILES[self.profile][task.capability] - 0.04 * (task.difficulty - 1))
        ans = task.reference_answer if rng.random() < p else corrupt(task, rng)
        text = format_truth(ans)
        if rng.random() < 0.2 and task.answer_type != "json":
            text = f"Answer: {text}."
        return _resp(text, t0)


# --------------------------------------------------------------------------- #
# Real HTTP adapters (stdlib only)
# --------------------------------------------------------------------------- #
class _HttpAdapter:
    simulated = False

    def __init__(self, api_key: str | None, base_url: str, model: str, *, timeout: float = 90.0,
                 max_retries: int = 3, sleep: Callable[[float], None] = time.sleep):
        if not api_key:
            raise AdapterConfigError(f"{self.__class__.__name__}: API key not set (see .env.example)")
        self.api_key, self.base_url, self.model = api_key, base_url.rstrip("/"), model
        self.timeout, self.max_retries, self.sleep = timeout, max_retries, sleep

    def _post(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:300]
                last = RuntimeError(f"http_{exc.code}: {body}")
                if exc.code not in (429, 500, 502, 503, 504, 529) or attempt == self.max_retries:
                    raise last
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = RuntimeError(f"network_error: {exc}")
                if attempt == self.max_retries:
                    raise last
            self.sleep(min(30.0, 1.5 * (2 ** attempt)))
        raise last or RuntimeError("request failed")

    def _guard(self, fn: Callable[[], str]) -> ModelResponse:
        t0 = time.time()
        try:
            return _resp(fn(), t0)
        except Exception as exc:                       # noqa: BLE001 - every failure becomes a logged error
            return _resp("", t0, redact(str(exc), [self.api_key]))


def _b64(path: Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


class AnthropicAdapter(_HttpAdapter):
    def __init__(self, api_key: str | None = None, model: str | None = None, base_url: str | None = None, **kw: Any):
        model = model or os.environ.get("SAFESIGHT_MODEL", "claude-sonnet-5-5")
        super().__init__(api_key or os.environ.get("ANTHROPIC_API_KEY"),
                         base_url or os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"), model, **kw)
        self.name = f"anthropic:{model}"

    def answer(self, image_path: Path, question: str) -> ModelResponse:
        def call() -> str:
            payload = {"model": self.model, "max_tokens": 512, "temperature": 0, "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64(image_path)}},
                {"type": "text", "text": question}]}]}
            headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
            out = self._post(f"{self.base_url}/v1/messages", headers, payload)
            return "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        return self._guard(call)


class OpenAICompatibleAdapter(_HttpAdapter):
    def __init__(self, api_key: str | None = None, model: str | None = None, base_url: str | None = None, **kw: Any):
        model = model or os.environ.get("SAFESIGHT_OPENAI_MODEL", "gpt-4o")
        super().__init__(api_key or os.environ.get("OPENAI_API_KEY"),
                         base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"), model, **kw)
        self.name = f"openai:{model}"

    def answer(self, image_path: Path, question: str) -> ModelResponse:
        def call() -> str:
            payload = {"model": self.model, "max_tokens": 512, "temperature": 0, "messages": [{"role": "user", "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64(image_path)}"}}]}]}
            headers = {"Authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
            out = self._post(f"{self.base_url}/chat/completions", headers, payload)
            content = out["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            return content or ""
        return self._guard(call)


class BlindAdapter:
    """Control condition: the same model and prompt, but every image is replaced by a blank floor.

    The gap between a model and its blind twin is the *image gain*: how much of its score really comes
    from looking at the picture rather than from priors and wording.
    """
    simulated = False

    def __init__(self, inner: "VisionModelAdapter", size: tuple[int, int] = (960, 640)):
        from PIL import Image
        self.inner = inner
        self.name = f"blind-{inner.name}"
        self.blank = Path(tempfile.mkdtemp(prefix="safesight_blank_")) / "image.png"
        Image.new("RGB", size, (231, 229, 223)).save(self.blank)

    def answer(self, image_path: Path, question: str) -> ModelResponse:
        return self.inner.answer(self.blank, question)


def get_adapter(spec: str, *, tasks: dict[str, TaskSpec] | None = None, seed: int = 0) -> VisionModelAdapter:
    """Build an adapter from a CLI spec: random | prior | mock | sim:<profile> | anthropic[:model] | openai[:model] | blind:<any real adapter>."""
    kind, _, arg = spec.partition(":")
    if kind == "blind":
        inner = get_adapter(arg, tasks=tasks, seed=seed)
        if getattr(inner, "needs_truth", False):
            raise AdapterConfigError("blind: wraps a real model or baseline, not a simulated adapter")
        return BlindAdapter(inner)
    if kind == "random":
        return RandomAdapter(seed)
    if kind == "prior":
        return PriorAdapter()
    if kind in ("mock", "sim"):
        if tasks is None:
            raise AdapterConfigError(f"adapter {spec!r} needs a loaded dataset")
        return OracleAdapter(tasks) if kind == "mock" else SimulatedAdapter(tasks, arg or "medium", seed)
    if kind == "anthropic":
        return AnthropicAdapter(model=arg or None)
    if kind == "openai":
        return OpenAICompatibleAdapter(model=arg or None)
    raise AdapterConfigError(f"unknown adapter {spec!r}")
