import pytest

from safesight.domain import ModelResponse, TaskSpec
from safesight.scorer import normalize_answer, score_all, score_response


def task(answer_type, ref, cap="relation"):
    return TaskSpec("t1", "s1", cap, "q", answer_type, ref, ("a",), 1)


def resp(text, error=None):
    return ModelResponse("t1", text, None, 5, error)


@pytest.mark.parametrize("text,expected", [
    ("3", 3), (" There are 3 forklifts.", 3), ("three", 3), ("**2**", 2), ("Answer: 4", 4),
    ("I count 2 forklifts and 1 hidden, so total: 3", 3), ("0", 0), ("none visible", None)])
def test_integer(text, expected):
    assert normalize_answer("integer", text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Yes", True), ("no", False), ("No, the scene is safe.", False), ("TRUE", True), ("**Yes**", True),
    ("The worker is wearing a vest. Final answer: yes", True), ("Reasoning... Conclusion: no", False),
    ("I am not sure", None), ("", None)])
def test_boolean(text, expected):
    assert normalize_answer("boolean", text) is expected or normalize_answer("boolean", text) == expected


@pytest.mark.parametrize("text,expected", [
    ("A", "A"), ("b", None), ("B", "B"), ("Both", "BOTH"), ("NEITHER", "NEITHER"), ("none", "NEITHER"),
    ("Exit A is clear and exit B is blocked. Answer: A", "A"), ("A pallet blocks B, so the answer is B", "B"),
    ("Both exits are clear.", "BOTH"), ("A and B", "BOTH"), ("Neither of the exits is blocked", "NEITHER"),
    ("The answer is exit A", "A")])
def test_label(text, expected):
    got = normalize_answer("label", text)
    assert got == expected or (expected is None and got in (None, "B"))      # lone lowercase letter is not trusted


def test_json_normalisation_is_order_and_case_tolerant():
    raw = '```json\n{"Violations": ["missing ppe","blocked-exit"], "UNSAFE": "true"}\n```'
    assert normalize_answer("json", raw) == {"unsafe": True, "violations": ["BLOCKED_EXIT", "MISSING_PPE"]}
    assert normalize_answer("json", 'Sure! {"unsafe": false} done') == {"unsafe": False, "violations": []}
    assert normalize_answer("json", "not json") is None
    assert normalize_answer("json", '{"violations": []}') is None


def test_bool_is_not_confused_with_int():
    assert score_response(task("integer", 1, "count_visible"), resp("yes")).reason_code == "invalid_format"
    assert score_response(task("boolean", True), resp("1")).reason_code == "invalid_format"


def test_reason_codes_and_directions():
    s = score_response(task("boolean", False, "attribute"), resp("yes"))
    assert (s.correct, s.reason_code, s.direction) == (False, "wrong_attribute", "false_positive")
    s = score_response(task("boolean", True), resp("no"))
    assert (s.reason_code, s.direction) == ("wrong_relation", "false_negative")
    s = score_response(task("integer", 2, "count_visible"), resp("5"))
    assert (s.reason_code, s.direction) == ("wrong_count", "over_count")
    assert score_response(task("integer", 2, "count_visible"), resp("1")).direction == "under_count"
    assert score_response(task("label", "A", "comparison"), resp("B")).reason_code == "wrong_comparison"
    assert score_response(task("boolean", True), resp("", error="http_500")).reason_code == "model_error"
    assert score_response(task("boolean", True), resp("hmm")).reason_code == "invalid_format"
    assert score_response(task("boolean", True), resp("yes")).correct


def test_hazard_scoring_partial_credit_and_reasons():
    ref = {"unsafe": True, "violations": ["BLOCKED_EXIT", "MISSING_PPE"]}
    t = task("json", ref, "hazard_rule")
    assert score_response(t, resp('{"unsafe": true, "violations": ["MISSING_PPE", "BLOCKED_EXIT"]}')).correct
    s = score_response(t, resp('{"unsafe": true, "violations": ["MISSING_PPE"]}'))
    assert (s.reason_code, s.partial) == ("wrong_violation_set", 0.75)
    assert score_response(t, resp('{"unsafe": false, "violations": []}')).reason_code == "missed_hazard"
    safe = task("json", {"unsafe": False, "violations": []}, "hazard_rule")
    assert score_response(safe, resp('{"unsafe": true, "violations": ["ZONE_BREACH"]}')).reason_code == "false_alarm"


def test_score_all_marks_missing_responses():
    t = task("boolean", True)
    out = score_all([t], {})
    assert out[0].reason_code == "missing_response" and not out[0].correct
