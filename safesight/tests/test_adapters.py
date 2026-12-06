import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from safesight.adapters import (AdapterConfigError, AnthropicAdapter, OpenAICompatibleAdapter, OracleAdapter,
                                PriorAdapter, RandomAdapter, SimulatedAdapter, get_adapter, infer_answer_space, redact)
from safesight.domain import TaskSpec
from safesight.scorer import normalize_answer, score_response

QUESTIONS = {
    "integer": "How many forklifts are visible? Answer with a single integer.",
    "boolean": "Is exit A obstructed? Answer yes or no.",
    "label": "Which exit is blocked? Answer with exactly one of: A, B, BOTH, NEITHER.",
    "json": 'Is it unsafe? Respond with JSON only: {"unsafe": true|false, "violations": [codes]}',
}


@pytest.fixture()
def image(tmp_path):
    p = tmp_path / "t-abc" / "image.png"
    p.parent.mkdir()
    p.write_bytes(b"\x89PNG fake image bytes")
    return p


def test_answer_space_inference():
    for kind, q in QUESTIONS.items():
        assert infer_answer_space(q) == kind


def test_baselines_are_deterministic_blind_and_parseable(image):
    for kind, q in QUESTIONS.items():
        a, b = RandomAdapter(1).answer(image, q), RandomAdapter(1).answer(image, q)
        assert a.raw_text == b.raw_text and normalize_answer(kind, a.raw_text) is not None
        assert normalize_answer(kind, PriorAdapter().answer(image, q).raw_text) is not None
    answers = {RandomAdapter(s).answer(image, QUESTIONS["boolean"]).raw_text for s in range(20)}
    assert answers == {"yes", "no"}


def task(ref, answer_type="boolean", cap="relation", diff=1):
    return TaskSpec("t-abc", "sc", cap, "q", answer_type, ref, ("e",), diff)


def test_oracle_is_perfect_and_simulated_is_labelled(image):
    t = task({"unsafe": True, "violations": ["MISSING_PPE"]}, "json", "hazard_rule")
    oracle = OracleAdapter({"t-abc": t})
    assert oracle.simulated and score_response(t, oracle.answer(image, "q")).correct
    sim = SimulatedAdapter({"t-abc": t}, "weak")
    assert sim.simulated and sim.name == "sim-weak"
    with pytest.raises(AdapterConfigError):
        SimulatedAdapter({"t-abc": t}, "genius")


def test_simulated_profiles_are_ordered_and_produce_wrong_answers_of_every_type(image):
    tasks = {f"t{i}": TaskSpec(f"t{i}", "s", "relation", "q", "boolean", i % 2 == 0, ("e",), 1) for i in range(300)}
    def acc(profile):
        sim = SimulatedAdapter(tasks, profile)
        ok = 0
        for tid, t in tasks.items():
            r = sim.answer(Path(tid) / "image.png", "q")
            ok += score_response(t, r).correct
        return ok / len(tasks)
    assert acc("strong") > acc("medium") > acc("weak") + 0.1
    wrong = {"integer": TaskSpec("a", "s", "count_visible", "q", "integer", 3, ("e",), 1),
             "label": TaskSpec("b", "s", "comparison", "q", "label", "A", ("e",), 1),
             "json": TaskSpec("c", "s", "hazard_rule", "q", "json", {"unsafe": True, "violations": ["MISSING_PPE"]}, ("e",), 4)}
    from safesight.adapters import corrupt
    import random
    for t in wrong.values():
        for seed in range(20):
            assert corrupt(t, random.Random(seed)) != t.reference_answer


def test_factory_and_errors(monkeypatch):
    assert get_adapter("random").name == "random" and get_adapter("prior").name == "prior"
    with pytest.raises(AdapterConfigError):
        get_adapter("mock")                      # needs a dataset
    with pytest.raises(AdapterConfigError):
        get_adapter("telepathy")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(AdapterConfigError):
        get_adapter("anthropic")
    with pytest.raises(AdapterConfigError):
        get_adapter("openai")


def test_redaction():
    assert "sk-abcdefgh12345" not in redact("bad key sk-abcdefgh12345 here")
    assert "TOPSECRET" not in redact("oops TOPSECRET", ["TOPSECRET"])
    assert "Bearer" not in redact("Authorization: Bearer abc.def")


class _Server:
    def __init__(self, handler):
        self.requests: list[dict] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
                status, payload = handler(len(outer.requests), body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass
        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def test_anthropic_adapter_request_shape_and_parsing(image):
    srv = _Server(lambda n, b: (200, {"content": [{"type": "text", "text": "Yes"}, {"type": "tool_use"}]}))
    try:
        ad = AnthropicAdapter(api_key="k-test", model="m-1", base_url=srv.url, sleep=lambda s: None)
        r = ad.answer(image, "PROMPT TEXT")
    finally:
        srv.close()
    assert r.raw_text == "Yes" and r.error is None and r.latency_ms >= 0
    req = srv.requests[0]
    assert req["path"] == "/v1/messages" and req["headers"]["x-api-key"] == "k-test"
    body = req["body"]
    assert body["model"] == "m-1" and body["temperature"] == 0
    parts = body["messages"][0]["content"]
    assert parts[0]["type"] == "image" and parts[0]["source"]["media_type"] == "image/png" and parts[1] == {"type": "text", "text": "PROMPT TEXT"}
    assert set(body) == {"model", "max_tokens", "temperature", "messages"}


def test_openai_compatible_adapter_request_shape_and_parsing(image):
    srv = _Server(lambda n, b: (200, {"choices": [{"message": {"content": "B"}}]}))
    try:
        ad = OpenAICompatibleAdapter(api_key="k-test", model="gpt-x", base_url=srv.url + "/v1", sleep=lambda s: None)
        r = ad.answer(image, "Q")
    finally:
        srv.close()
    assert r.raw_text == "B"
    req = srv.requests[0]
    assert req["path"] == "/v1/chat/completions" and req["headers"]["authorization"] == "Bearer k-test"
    content = req["body"]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Q"} and content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_retries_on_429_then_succeeds_and_records_nothing_secret(image):
    srv = _Server(lambda n, b: (429, {"error": "slow down"}) if n < 3 else (200, {"content": [{"type": "text", "text": "ok"}]}))
    sleeps = []
    try:
        r = AnthropicAdapter(api_key="k", model="m", base_url=srv.url, sleep=sleeps.append).answer(image, "Q")
    finally:
        srv.close()
    assert r.raw_text == "ok" and len(srv.requests) == 3 and len(sleeps) == 2


def test_hard_errors_are_captured_and_redacted(image):
    srv = _Server(lambda n, b: (401, {"error": "invalid key sk-SECRETVALUE123456"}))
    try:
        r = AnthropicAdapter(api_key="sk-SECRETVALUE123456", model="m", base_url=srv.url, sleep=lambda s: None).answer(image, "Q")
    finally:
        srv.close()
    assert r.raw_text == "" and r.error and "SECRETVALUE" not in r.error and r.error.startswith("http_401")
    assert len(srv.requests) == 1                                            # 401 is not retried


def test_unreachable_server_becomes_an_error_not_an_exception(image):
    r = OpenAICompatibleAdapter(api_key="k", base_url="http://127.0.0.1:9", max_retries=1, sleep=lambda s: None).answer(image, "Q")
    assert r.error and r.error.startswith("network_error")
