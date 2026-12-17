"""Unit tests for every evaluation metric against values worked out by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from parallax.core.schemas import Case, Claim, ClaimStatus
from parallax.pipelines.evaluation import metrics as M
from parallax.pipelines.evaluation.prometheus import prometheus_text
from parallax.pipelines.evaluation.runner import check_mark, parse_mark


def reid_fixture():
    # Query 0 is person 1 on camera 1; query 1 is person 2 on camera 1.
    q_pids, q_cams = np.array([1, 2]), np.array([1, 1])
    g_pids = np.array([1, 2, 1, 3, 1])
    g_cams = np.array([1, 2, 2, 3, 3])
    sim = np.array([
        [0.99, 0.90, 0.80, 0.70, 0.60],  # the 0.99 entry is the same person on the same camera: excluded
        [0.10, 0.95, 0.20, 0.30, 0.40],
    ])
    return sim, q_pids, g_pids, q_cams, g_cams


def test_rank_k_and_map():
    args = reid_fixture()
    # Query 0 after exclusion: [p2, p1, p3, p1] so the first hit is at rank 2, AP = (1/2 + 2/4) / 2 = 0.5.
    # Query 1: [p2, ...] so a hit at rank 1, AP = 1.
    assert M.rank_k(*args, k=1) == pytest.approx(0.5)
    assert M.rank_k(*args, k=2) == pytest.approx(1.0)
    assert M.mAP(*args) == pytest.approx(0.75)


def test_average_precision_and_no_match():
    assert M.average_precision(np.array([1, 0, 1])) == pytest.approx((1 + 2 / 3) / 2)
    assert math.isnan(M.average_precision(np.array([0, 0])))


def test_far_frr():
    r = M.far_frr_at([0.9, 0.8, 0.4], [0.1, 0.5, 0.7, 0.3], 0.6)
    assert r["far"] == pytest.approx(0.25)
    assert r["frr"] == pytest.approx(1 / 3)


def test_fnir_at_fpir():
    nonmate = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    r = M.fnir_at_fpir([0.95, 0.85, 0.92], [1, 1, 2], nonmate, fpir=0.2)
    # Threshold 0.9 lets two of ten non-mated searches through (FPIR 0.2). The 0.85 mate falls
    # below it and the third mate is at rank 2, so two of three mated searches miss.
    assert r["threshold"] == pytest.approx(0.9)
    assert r["fpir"] == pytest.approx(0.2)
    assert r["fnir"] == pytest.approx(2 / 3)


def test_fnir_threshold_with_ties():
    r = M.fnir_at_fpir([0.6], [1], [0.5, 0.5, 0.5, 0.1], fpir=0.5)
    assert r["threshold"] > 0.5 and r["fpir"] == 0.0
    assert r["fnir"] == 0.0


def test_idf1_differs_from_frame_accuracy_on_a_split():
    # One person seen for 10 frames: the system gives id 1 for five frames and id 2 for five.
    gt = ["A"] * 10
    pred = ["1"] * 5 + ["2"] * 5
    m = M.identity_metrics(gt, pred)
    assert m["majority_accuracy"] == pytest.approx(1.0)  # both ids map to A, so frame accuracy hides the split
    assert m["idf1"] == pytest.approx(0.5)  # IDTP 5, so 2 * 5 / (10 + 10)
    assert m["splits"] == 1 and m["merges"] == 0
    assert M.id_switches(gt, pred) == 1


def test_identity_merge_and_misses():
    m = M.identity_metrics(["A"] * 4 + ["B"] * 4, ["1"] * 8)
    assert m["idf1"] == pytest.approx(0.5) and m["merges"] == 1 and m["splits"] == 0
    assert m["wrong_id_rate"] == pytest.approx(0.5)
    m = M.identity_metrics(["A", "A", "A", None], ["1", "1", None, "2"])
    assert m["idf1"] == pytest.approx(4 / 6)  # IDTP 2, three ground-truth and three predicted observations
    assert m["idp"] == pytest.approx(2 / 3) and m["idr"] == pytest.approx(2 / 3)


def test_wrong_ids_are_told_apart_as_merges_and_splits():
    split = M.identity_metrics(["A"] * 10, ["1"] * 5 + ["2"] * 5)
    assert split["wrong_id_rate"] == pytest.approx(0.5)
    assert split["split_share"] == pytest.approx(0.5) and split["merged_share"] == pytest.approx(0.0), "one person, two ids: nobody is misnamed"
    merge = M.identity_metrics(["A"] * 6 + ["B"] * 4, ["1"] * 10)
    assert merge["merged_share"] == pytest.approx(0.4) and merge["split_share"] == pytest.approx(0.0), "B is shown with A's id"


def test_identity_weights_equal_expansion():
    gt, pred, w = ["A", "A", "B"], ["1", "2", "2"], [3, 1, 4]
    expanded_gt = ["A"] * 3 + ["A"] + ["B"] * 4
    expanded_pr = ["1"] * 3 + ["2"] + ["2"] * 4
    assert M.idf1(gt, pred, w) == pytest.approx(M.idf1(expanded_gt, expanded_pr))
    assert M.idf1(gt, pred, w) == pytest.approx(2 * 7 / 16)


def test_hungarian_matches_scipy():
    scipy_opt = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(0)
    for shape in [(1, 1), (3, 3), (4, 6), (7, 2), (12, 12)]:
        w = rng.integers(0, 20, size=shape).astype(float)
        r, c = M.linear_sum_assignment_max(w)
        r2, c2 = scipy_opt.linear_sum_assignment(w, maximize=True)
        assert w[r, c].sum() == pytest.approx(w[r2, c2].sum())
        assert len(set(r)) == len(r) and len(set(c)) == len(c)


def test_id_switches_ignores_misses():
    assert M.id_switches(["A", "A", "A", "A"], ["1", None, "1", "2"]) == 1
    assert M.id_switches(["A", "B", "A"], ["1", "2", "1"]) == 0


def test_frame_auc_hand_and_ties():
    assert M.frame_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert M.frame_auc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)
    assert M.frame_auc([0.2, 0.5, 0.5, 0.9], [0, 0, 1, 1]) == pytest.approx(0.875)
    assert math.isnan(M.frame_auc([0.1, 0.2], [1, 1]))


def test_frame_auc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    s = np.round(rng.random(500), 2)  # rounding creates many ties
    y = (rng.random(500) < s).astype(int)
    assert M.frame_auc(s, y) == pytest.approx(sk.roc_auc_score(y, s))


def test_precision_recall_at():
    r = M.precision_recall_at([0.9, 0.8, 0.3, 0.2], [1, 0, 1, 0], 0.5)
    assert (r["precision"], r["recall"], r["f1"]) == pytest.approx((0.5, 0.5, 0.5))


def test_false_alarms_per_hour():
    scores = [0, 1, 1, 0, 1, 0, 0, 1]
    labels = [0, 0, 0, 0, 1, 0, 0, 0]
    # Eight frames spanning exactly one hour; runs at frames 1-2 and 7 are false, run at 4 is real.
    assert M.false_alarms_per_hour(scores, labels, 0.5, fps=8 / 3600) == pytest.approx(2.0)
    s2 = [0, 0, 0, 1, 1, 0, 0, 0]
    assert M.false_alarms_per_hour(s2, [0] * 8, 0.5, fps=8 / 3600) == pytest.approx(1.0)
    assert M.false_alarms_per_hour(s2, [0] * 8, 0.5, fps=8 / 3600, segments=list("aaaabbbb")) == pytest.approx(2.0)


def test_search_metrics():
    ranked = [["a", "b", "c"], ["d", "e", "f"]]
    pos = [["c"], ["x"]]
    assert M.recall_at_k(ranked, pos, 1) == 0.0
    assert M.recall_at_k(ranked, pos, 3) == pytest.approx(0.5)
    assert M.mean_reciprocal_rank(ranked, pos) == pytest.approx(1 / 6)


def test_evidential_soundness_with_schema_cases():
    case = Case(
        case_id="c", origin="event", opened_at=0.0,
        claims=[Claim(claim_id="k1", text="", source="store", status=ClaimStatus.verified),
                Claim(claim_id="k2", text="", source="vlm", status=ClaimStatus.rejected)],
        explanation=[{"text": "a", "claim_ids": ["k1"]}, {"text": "b", "claim_ids": ["k1", "k2"]}, {"text": "c"}],
    )
    r = M.evidential_soundness([case, {"claims": [], "explanation": [{"text": "d", "claims": ["missing"]}]}])
    assert r["sentences"] == 4 and r["sound_sentences"] == 1 and r["uncited_sentences"] == 1
    assert r["evidential_soundness"] == pytest.approx(0.25)


def test_abstention_effect():
    with_ab = [("normal", "normal"), ("insufficient", "abnormal"), ("abnormal", "normal"), ("abnormal", "abnormal")]
    without = [("normal", "normal"), ("normal", "abnormal"), ("abnormal", "normal"), ("abnormal", "abnormal")]
    r = M.abstention_effect(with_ab, without)
    assert r["wrong_rate_with"] == pytest.approx(0.25)
    assert r["wrong_rate_without"] == pytest.approx(0.5)
    assert r["reduction"] == pytest.approx(0.25)
    assert r["coverage"] == pytest.approx(0.75)
    assert r["selective_error"] == pytest.approx(1 / 3)


def test_replay_success_rate():
    assert M.replay_success_rate([{"ok": True}, {"ok": False}, True]) == pytest.approx(2 / 3)
    assert math.isnan(M.replay_success_rate([]))


def test_pass_marks():
    assert parse_mark(">=0.85") == (">=", 0.85)
    assert parse_mark("<= 2") == ("<=", 2.0)
    assert parse_mark("==1") == ("==", 1.0)
    assert parse_mark(0.5) == (">=", 0.5)
    assert parse_mark("1e-3") == (">=", 0.001)
    with pytest.raises(ValueError):
        parse_mark("about 0.8")
    assert check_mark(0.85, ">=0.85") and not check_mark(0.849, ">=0.85")
    assert check_mark(0.1, "<=0.15") and not check_mark(0.2, "<=0.15")
    assert check_mark(1.0, "==1.0") and not check_mark(0.99, "==1")
    assert not check_mark(None, ">=0") and not check_mark(float("nan"), ">=0")


def test_prometheus_text():
    text = prometheus_text({"fps": 12.5, "running": True, "tier_counts": {"1": 10, "2": 3}, "latency_ms": {"p50": 40},
                            "site": "demo", "bad-name": 1}, labels={"site": "demo"})
    lines = text.strip().splitlines()
    assert "# TYPE parallax_fps gauge" in lines
    assert 'parallax_fps{site="demo"} 12.5' in lines
    assert 'parallax_running{site="demo"} 1' in lines
    assert 'parallax_tier_counts{key="1",site="demo"} 10' in lines
    assert 'parallax_latency_ms_p50{site="demo"} 40' in lines
    assert 'parallax_bad_name{site="demo"} 1' in lines
    assert not any("site\"} demo" in l for l in lines)


def test_clean_nan():
    assert M.clean({"a": float("nan"), "b": [1.0, float("inf")], "c": np.float32(0.5)}) == {"a": None, "b": [1.0, None], "c": 0.5}


def test_pushgateway_run_metrics_text():
    from parallax.pipelines.evaluation.pushgateway import run_metrics_text

    run = {
        "run_id": "20261217T030000Z-abcdef",
        "git_commit": "deadbee",
        "results": [
            {"suite": "anomaly-fall-le2i", "status": "pass", "gate": True, "regressions": [],
             "seconds": 12.3, "metrics": {"window_auc": 0.87, "video_false_alarm_rate": 0.1}},
            {"suite": "live-monitors", "status": "fail", "gate": False,
             "regressions": [{"metric": "escalation_rate", "baseline": 0.1, "value": 0.3, "worse_by": 0.2, "tolerance": 0.01}],
             "seconds": 1.0, "metrics": {"escalation_rate": 0.3}},
            {"suite": "reid-chirla-longterm", "status": "skipped", "reason": "no data", "metrics": {}},
        ],
    }
    text = run_metrics_text(run, "campus_gpu")
    lines = text.strip().splitlines()
    assert 'parallax_eval_suite_pass{site="campus_gpu",suite="anomaly-fall-le2i"} 1' in lines
    assert 'parallax_eval_suite_gate{site="campus_gpu",suite="anomaly-fall-le2i"} 1' in lines
    assert 'parallax_eval_metric{site="campus_gpu",suite="anomaly-fall-le2i",metric="window_auc"} 0.87' in lines
    assert 'parallax_eval_suite_pass{site="campus_gpu",suite="live-monitors"} 0' in lines
    assert 'parallax_eval_suite_regressions{site="campus_gpu",suite="live-monitors"} 1' in lines
    # a skipped suite has no pass/fail verdict, so it is never reported as a false pass or fail,
    # but its state is still published, so the dashboard can show that it did not run rather than
    # showing nothing at all for it
    assert 'parallax_eval_suite_state{site="campus_gpu",suite="reid-chirla-longterm",module="other",state="skipped"} 1' in lines
    assert not any(l.startswith("parallax_eval_suite_pass{") and "reid-chirla-longterm" in l for l in lines)
    assert not any(l.startswith("parallax_eval_suite_gate{") and "reid-chirla-longterm" in l for l in lines)
    assert 'parallax_eval_run_info{site="campus_gpu",run_id="20261217T030000Z-abcdef",commit="deadbee"} 1' in lines


def test_model_quality_dashboard_only_queries_metrics_the_publisher_emits():
    """The dashboard is read against live Prometheus data, so a typo in a panel's query would
    only ever show as a silently empty panel; check it against the publisher's own metric names."""
    import json
    import re
    from pathlib import Path

    from parallax.pipelines.evaluation.pushgateway import run_metrics_text

    sample = run_metrics_text({
        "run_id": "r1", "git_commit": "c1",
        "results": [{"suite": "s", "status": "pass", "gate": True, "regressions": [], "seconds": 1.0, "metrics": {"m": 1.0}}],
    }, "site")
    # The metric a toy run happens to carry a value for is not the question: every name the
    # publisher ever declares, via its own HELP/TYPE header, is a name the dashboard may rely on.
    published = {line.split(" ")[2] for line in sample.splitlines() if line.startswith("# TYPE ")}

    dash = json.loads((Path(__file__).resolve().parents[1] / "configs" / "monitoring" / "grafana" / "dashboards" / "parallax_model_quality.json").read_text())
    assert any(v["name"] == "site" for v in dash["templating"]["list"])
    used = set()
    for p in dash["panels"]:
        for t in p.get("targets", []):
            used |= set(re.findall(r"parallax_eval_\w+", t["expr"]))
    assert used <= published, f"dashboard queries a metric the publisher never emits: {used - published}"
    assert used, "the dashboard should reference at least one published metric"


def test_pushgateway_coverage_metrics_text(tmp_path):
    from parallax.pipelines.evaluation.pushgateway import coverage_metrics_text

    xml = tmp_path / "coverage.xml"
    xml.write_text(
        '<?xml version="1.0" ?>\n'
        '<coverage line-rate="0.8164" lines-valid="22594" lines-covered="18446"></coverage>\n',
        encoding="utf-8",
    )
    text = coverage_metrics_text(xml, commit="f8d04f8")
    lines = text.strip().splitlines()
    assert 'parallax_test_coverage_percent{commit="f8d04f8"} 81.64' in lines
    assert 'parallax_test_coverage_lines_covered{commit="f8d04f8"} 18446' in lines
    assert 'parallax_test_coverage_lines_total{commit="f8d04f8"} 22594' in lines


def test_pushgateway_push_coverage_reports_an_unreachable_gateway(tmp_path, monkeypatch):
    from parallax.pipelines.evaluation import pushgateway

    xml = tmp_path / "coverage.xml"
    xml.write_text('<coverage line-rate="0.8" lines-valid="10" lines-covered="8"></coverage>', encoding="utf-8")

    def boom(*a, **k):
        raise pushgateway.urllib.error.URLError("connection refused")

    monkeypatch.setattr(pushgateway.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="could not reach the pushgateway"):
        pushgateway.push_coverage(xml, "http://localhost:9091")


def test_model_quality_dashboard_coverage_panel_matches_the_publisher():
    import json
    import re
    from pathlib import Path

    dash_path = Path(__file__).resolve().parents[1] / "configs" / "monitoring" / "grafana" / "dashboards" / "parallax_model_quality.json"
    dash = json.loads(dash_path.read_text())
    used = set()
    for p in dash["panels"]:
        for t in p.get("targets", []):
            used |= set(re.findall(r"parallax_test_coverage_\w+", t["expr"]))
    assert "parallax_test_coverage_percent" in used, "add a panel that reads parallax_test_coverage_percent"


def test_pushgateway_push_run_reports_an_unreachable_gateway(monkeypatch):
    from parallax.pipelines.evaluation import pushgateway

    def boom(*a, **k):
        raise pushgateway.urllib.error.URLError("connection refused")

    monkeypatch.setattr(pushgateway.urllib.request, "urlopen", boom)
    run = {"run_id": "r1", "results": [{"suite": "s", "status": "pass", "gate": True, "metrics": {}}]}
    with pytest.raises(RuntimeError, match="could not reach the pushgateway"):
        pushgateway.push_run(run, "campus_gpu", "http://localhost:9091")
