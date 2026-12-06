import json
import threading

from safesight import analysis
from safesight.adapters import get_adapter
from safesight.analysis import ModelRun, outcome_kind, wilson
from safesight.domain import ModelResponse, ScoreResult, TaskSpec
from safesight.report import build_report, render_html, write_report
from safesight.runner import load_responses, results_path, run_adapter


class Counting:
    name, simulated = "counting", False

    def __init__(self, fail_first=False):
        self.calls, self.lock, self.fail_first = 0, threading.Lock(), fail_first

    def answer(self, image_path, question):
        with self.lock:
            self.calls += 1
            first = self.calls == 1
        if self.fail_first and first:
            return ModelResponse("", "", None, 1, "http_500: boom")
        return ModelResponse("", "yes", None, 1, None)


def test_results_are_cached_by_adapter_task_and_prompt_version(ds):
    ad = Counting()
    run_adapter(ad, ds, force=True, limit=12)
    assert ad.calls == 12
    run_adapter(ad, ds, limit=12)
    assert ad.calls == 12                                                    # fully served from cache
    run_adapter(ad, ds, force=True, limit=12)
    assert ad.calls == 24


def test_errors_are_logged_but_not_cached(ds):
    ad = Counting(fail_first=True)
    responses, scores = run_adapter(ad, ds, force=True, limit=6)
    assert responses[0].error == "http_500: boom" and scores[0].reason_code == "model_error"
    before = ad.calls
    run_adapter(ad, ds, limit=6)
    assert ad.calls == before + 1                                            # only the failed call is retried
    rows = [json.loads(l) for l in results_path(ds.root, "counting").read_text().splitlines()]
    assert {"task_id", "raw_text", "normalized_answer", "latency_ms", "error", "adapter", "prompt_version"} <= set(rows[0])


def test_concurrent_run_matches_sequential_run(ds):
    seq, _ = run_adapter(get_adapter("random", seed=3), ds, force=True, concurrency=1)
    par, _ = run_adapter(get_adapter("random", seed=3), ds, force=True, concurrency=6)
    assert [r.to_dict() for r in seq] == [r.to_dict() for r in par]
    assert [r.task_id for r in par] == [t.task_id for t in ds.tasks]
    assert set(load_responses(results_path(ds.root, "random"))) == {t.task_id for t in ds.tasks}


def test_oracle_scores_perfectly_through_the_whole_pipeline(ds):
    _, scores = run_adapter(get_adapter("mock", tasks=ds.by_id), ds, force=True)
    assert all(s.correct for s in scores)


def test_baselines_sit_near_chance(ds):
    _, rnd = run_adapter(get_adapter("random", seed=1), ds, force=True)
    _, pri = run_adapter(get_adapter("prior"), ds, force=True)
    assert sum(s.correct for s in rnd) / len(rnd) < 0.7 and sum(s.correct for s in pri) / len(pri) < 0.7


# ------------------------------- analysis ---------------------------------------- #
def T(tid, cap, layer, role="standalone", probes=(), group=None, pair=None, ref=True):
    return TaskSpec(tid, "s", cap, "q", "boolean", ref, ("e",), 1, counterfactual_group=group, layer=layer, role=role,
                    probe_ids=tuple(probes), pair_role=pair)


def S(tid, ok, reason=None, norm=None, direction=None):
    return ScoreResult(tid, ok, 1.0 if ok else 0.0, "correct" if ok else (reason or "wrong_relation"), norm, direction)


def test_taxonomy_blames_the_earliest_failing_layer():
    tasks = [T("c1", "reachability", "reasoning", "composite", ["p1", "p2"]), T("p1", "attribute", "perception", "probe"),
             T("p2", "relation", "spatial", "probe"), T("c2", "reachability", "reasoning", "composite", ["p3"]),
             T("p3", "relation", "spatial", "probe"), T("c3", "reachability", "reasoning", "composite", ["p4"]),
             T("p4", "relation", "spatial", "probe"), T("c4", "reachability", "reasoning", "composite"),
             T("s1", "relation", "spatial")]
    scores = {x.task_id: x for x in [S("c1", False), S("p1", False), S("p2", False), S("c2", False), S("p3", False),
                                     S("c3", False), S("p4", True), S("c4", False), S("s1", False, "invalid_format")]}
    tax = analysis.taxonomy(tasks, scores)["counts"]
    # perception: c1 (its perception probe failed) + p1 itself; spatial: p2, c2 (p3 failed), p3;
    # reasoning: c3 (its only probe passed); unattributed: c4 (no probes); format: s1
    assert tax["perception"] == 2 and tax["spatial"] == 3 and tax["reasoning"] == 1
    assert tax["unattributed"] == 1 and tax["format"] == 1


def test_composition_gap_counts_only_composites_with_all_probes_right():
    tasks = [T("c1", "hazard_rule", "reasoning", "composite", ["p1"]), T("p1", "relation", "spatial", "probe"),
             T("c2", "hazard_rule", "reasoning", "composite", ["p2"]), T("p2", "relation", "spatial", "probe"),
             T("c3", "hazard_rule", "reasoning", "composite", ["p3"]), T("p3", "relation", "spatial", "probe")]
    sc = {s.task_id: s for s in [S("c1", True), S("p1", True), S("c2", False), S("p2", True), S("c3", False), S("p3", False)]}
    comp = analysis.composition(tasks, sc)
    assert comp["all_probes_correct"] == 2 and comp["accuracy_given_all_probes_correct"] == 0.5
    assert comp["composition_gap"] == 0.5 and comp["failures_with_all_probes_correct"] == 1


def test_pair_outcomes_distinguish_stuck_from_responsive():
    tasks = [T("b1", "relation", "spatial", group="g1", pair="base", ref=False), T("v1", "relation", "spatial", group="g1", pair="flip", ref=True),
             T("b2", "relation", "spatial", group="g2", pair="base", ref=False), T("v2", "relation", "spatial", group="g2", pair="flip", ref=True),
             T("b3", "relation", "spatial", group="g3", pair="base", ref=False), T("v3", "relation", "spatial", group="g3", pair="control", ref=False)]
    sc = {s.task_id: s for s in [S("b1", True, norm=False), S("v1", True, norm=True),             # responsive
                                 S("b2", True, norm=False), S("v2", False, norm=False),             # stuck on "no"
                                 S("b3", True, norm=False), S("v3", False, norm=True)]}              # spurious flip
    po = analysis.pair_outcomes(tasks, sc)
    assert po["flip"] == {"both_correct": 1, "stuck": 1} and po["control"] == {"spurious_flip": 1}
    assert po["flip_pair_accuracy"] == 0.5 and po["stuck_rate"] == 0.5 and po["spurious_flip_rate"] == 1.0


def test_outcome_kinds_and_wilson():
    assert outcome_kind(S("x", True)) == "correct"
    assert outcome_kind(S("x", False, direction="false_positive")) == "hallucination"
    assert outcome_kind(S("x", False, direction="under_count")) == "miss"
    assert outcome_kind(S("x", False, "invalid_format")) == "format"
    lo, hi = wilson(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61 and wilson(0, 0) == (0.0, 0.0)


def test_html_report_is_self_contained_and_escapes_model_output(ds, tmp_path):
    runs = []
    for spec in ("random", "sim:strong"):
        run_adapter(get_adapter(spec, tasks=ds.by_id, seed=1), ds, force=True)
    from safesight.cli import load_runs
    runs = load_runs(ds)
    evil = '<script>alert(1)</script><img src=x onerror=alert(2)>'
    first = runs[0]
    first.responses[ds.tasks[0].task_id] = ModelResponse(ds.tasks[0].task_id, evil, None, 1, None)
    report = build_report(runs, ds.tasks, ds.manifest)
    html_path = write_report(report, ds, runs, tmp_path / "r.html")
    html = html_path.read_text()
    assert "<script>alert(1)" not in html and "onerror=alert" not in html.replace("&lt;img src=x onerror=alert(2)&gt;", "")
    assert "http://" not in html.replace("http://www.w3.org/2000/svg", "") and "https://" not in html
    for needle in ("Leaderboard", "Failure taxonomy", "Counterfactual consistency", "Validation evidence", "SIM"):
        assert needle in html
    assert html.count("<img") >= 3                                           # image + question + answer examples
    assert json.loads(html_path.with_suffix(".json").read_text())["models"]
