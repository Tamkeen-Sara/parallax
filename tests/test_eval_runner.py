"""Tests for the suite runner, the release gate, the evaluators and the CLI (CPU only, no network)."""

from __future__ import annotations

import json
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from parallax.core.bundle import export_bundle
from parallax.core.config import Settings, StoreConfig
from parallax.core.context import Context
from parallax.pipelines.evaluation import load_suites, run_gate, run_suites
from parallax.pipelines.evaluation.registry import SuiteError, filter_suites, normalise_suite

FAKE_EVALUATORS = '''
import json
from pathlib import Path
from parallax.pipelines.evaluation.runner import SkipSuite

def from_bundle(ctx, suite, bundle_dir):
    """Reads the score the test stored in the bundle's eval.json, as if it had evaluated the model."""
    if bundle_dir is None:
        raise SkipSuite("no bundle")
    score = json.loads((Path(bundle_dir) / "eval.json").read_text())["score"]
    return {"metrics": {"score": score, "false_alarms": 1.0}, "details": {"uses_bundle": True}}

def precomputed(ctx, suite, bundle_dir):
    return {"metrics": {"score": 0.99}, "details": {"uses_bundle": False}}

def missing_data(ctx, suite, bundle_dir):
    raise SkipSuite("dataset not downloaded")

def missing_file(ctx, suite, bundle_dir):
    open("/definitely/not/here.csv")

def crashes(ctx, suite, bundle_dir):
    raise RuntimeError("boom")

def flat(ctx, suite, bundle_dir):
    return {"score": 0.5, "note": "ignored"}

def search_fn(ctx, query, k, bundle_dir=None):
    assert bundle_dir is not None
    return [{"tracklet_id": "t1"}, {"tracklet_id": "t2"}][:k] if query == "red shirt" else ["t9", "t2"]
'''


@pytest.fixture()
def env(tmp_path: Path, monkeypatch):
    (tmp_path / "fake_evals.py").write_text(FAKE_EVALUATORS)
    monkeypatch.syspath_prepend(str(tmp_path))
    s = Settings(store=StoreConfig(url=f"sqlite:///{tmp_path}/db.sqlite", evidence_dir=str(tmp_path / "evidence"),
                                   eventlog_path=str(tmp_path / "runs" / "eventlog.jsonl"),
                                   artifacts_dir=str(tmp_path / "artifacts")))
    return Context.from_settings(s), tmp_path


def make_bundle(ctx, tmp: Path, version: str, score: float) -> str:
    w = tmp / f"w_{version}.npy"
    np.save(w, np.zeros(3))
    z = export_bundle(tmp / f"bundle_{version}", "anomaly", "unusual_motion", "fake", {"weights.npy": w},
                      framework="numpy", version=version, metrics={"score": score}, calibration={"threshold": 0.5})
    return ctx.registry.import_bundle(z)["version"]


def suite(name, evaluator, gate=True, marks=None, **kw):
    return normalise_suite({"name": name, "module": "anomaly", "component": "unusual_motion",
                            "evaluator": f"fake_evals.{evaluator}", "gate": gate,
                            "pass_marks": marks if marks is not None else {"score": ">=0.80"},
                            "metrics": ["score", "false_alarms"], "regression_tolerance": 0.01, **kw})


def status_of(ctx, version):
    return ctx.registry.list()["anomaly/unusual_motion"]["versions"][version]["status"]


def test_runner_skips_and_continues(env):
    ctx, tmp = env
    suites = [
        suite("skip", "missing_data"),
        suite("nofile", "missing_file"),
        suite("crash", "crashes"),
        suite("flat", "flat", gate=False, marks={"score": "<=0.6"}, component=None),
        normalise_suite({"name": "market", "module": "reid", "component": "appearance",
                         "evaluator": "parallax.pipelines.evaluation.evaluators.reid_retrieval",
                         "data": {"root": str(tmp / "nope")}, "pass_marks": {"rank1": ">=0.8"}}),
    ]
    run = run_suites(ctx, suites)
    st = {r["suite"]: r["status"] for r in run["results"]}
    assert st == {"skip": "skipped", "nofile": "skipped", "crash": "error", "flat": "pass", "market": "skipped"}
    assert "dataset not downloaded" in run["results"][0]["reason"]
    assert run["summary"]["status"] == "fail"  # the crash is an error
    folder = Path(run["report_dir"])
    assert (folder / "report.json").exists() and (folder / "report.md").exists()
    assert folder.parent == tmp / "runs" / "eval"
    assert ctx.store.get("eval_run", run["run_id"])["summary"]["error"] == 1
    assert ctx.log.records(kind="eval.run")


def test_missing_metric_fails_the_mark(env):
    ctx, _ = env
    run = run_suites(ctx, [suite("flat", "flat", gate=False, marks={"recall": ">=0.5"}, component=None)])
    r = run["results"][0]
    assert r["status"] == "fail" and r["checks"]["recall"]["reason"] == "metric not reported by the evaluator"


def test_gate_refuses_without_evidence(env):
    ctx, tmp = env
    v = make_bundle(ctx, tmp, "1.0.0", 0.95)
    d = run_gate(ctx, "anomaly", "unusual_motion", v, suites=[])
    assert d["status"] == "no_evidence" and not d["promoted"]
    d = run_gate(ctx, "anomaly", "unusual_motion", v, suites=[suite("skip", "missing_data")])
    assert d["status"] == "no_evidence" and not d["promoted"]
    assert status_of(ctx, v) == "staged"
    assert ctx.registry.resolve("anomaly", "unusual_motion") is None
    d = run_gate(ctx, "anomaly", "unusual_motion", v, suites=[suite("pre", "precomputed")])
    assert d["status"] == "no_evidence" and "not evidence" in " ".join(d["reasons"])
    d = run_gate(ctx, "anomaly", "unusual_motion", v, suites=[suite("ok", "from_bundle"), suite("skip", "missing_data")])
    assert d["status"] == "insufficient_evidence" and status_of(ctx, v) == "staged"
    assert run_gate(ctx, "anomaly", "unusual_motion", "9.9.9", suites=[])["status"] == "unknown_version"


def test_gate_promotes_rejects_and_detects_regression(env):
    ctx, tmp = env
    good = make_bundle(ctx, tmp, "1.0.0", 0.90)
    d = run_gate(ctx, "anomaly", "unusual_motion", good, suites=[suite("ok", "from_bundle")])
    assert d["status"] == "promoted" and d["promoted"]
    assert ctx.registry.list()["anomaly/unusual_motion"]["production"] == good
    assert ctx.registry.resolve("anomaly", "unusual_motion").name == good

    bad = make_bundle(ctx, tmp, "1.1.0", 0.70)
    d = run_gate(ctx, "anomaly", "unusual_motion", bad, suites=[suite("ok", "from_bundle")])
    assert d["status"] == "rejected" and status_of(ctx, bad) == "rejected"
    assert any("score" in r for r in d["reasons"])

    # Passes its mark (0.85 >= 0.80) but is 0.05 worse than production's last recorded 0.90.
    slip = make_bundle(ctx, tmp, "1.2.0", 0.85)
    d = run_gate(ctx, "anomaly", "unusual_motion", slip, suites=[suite("ok", "from_bundle")])
    assert d["status"] == "rejected" and "regressed" in " ".join(d["reasons"])
    assert ctx.registry.list()["anomaly/unusual_motion"]["production"] == good

    better = make_bundle(ctx, tmp, "1.3.0", 0.93)
    assert run_gate(ctx, "anomaly", "unusual_motion", better, suites=[suite("ok", "from_bundle")])["promoted"]
    assert status_of(ctx, good) == "archived"
    assert ctx.log.records(kind="eval.gate")


def test_regating_production_does_not_demote(env):
    ctx, tmp = env
    v = make_bundle(ctx, tmp, "1.0.0", 0.90)
    assert run_gate(ctx, "anomaly", "unusual_motion", v, suites=[suite("ok", "from_bundle")])["promoted"]
    d = run_gate(ctx, "anomaly", "unusual_motion", v, suites=[suite("strict", "from_bundle", marks={"score": ">=0.99"})])
    assert d["status"] == "production_failing"
    assert ctx.registry.list()["anomaly/unusual_motion"]["production"] == v and status_of(ctx, v) == "production"


def test_repository_suites_load():
    suites = load_suites(Path(__file__).resolve().parents[1] / "configs" / "suites")
    names = {s["name"] for s in suites}
    assert {"reid-retrieval-market1501", "reid-retrieval-celebreid", "reid-chirla-longterm", "mtmc-identity-demo",
            "anomaly-avenue", "search-rstpreid", "orchestrator-soundness", "live-monitors"} <= names
    gate = {s["name"] for s in filter_suites(suites, module="reid", component="appearance", gate_only=True)}
    assert gate == {"reid-retrieval-market1501", "reid-retrieval-celebreid"}
    assert filter_suites(suites, names=["reid_market1501"])[0]["name"] == "reid-retrieval-market1501"


def test_fall_gate_is_declared_for_the_two_public_sites_only():
    """The fall gate runs on Le2i, not any site's own footage, and no campus fall bundle is
    promoted yet, so a campus site's Evaluation tab must not list it as if it meant something there."""
    suites = load_suites(Path(__file__).resolve().parents[1] / "configs" / "suites")
    fall = next(s for s in suites if s["name"] == "anomaly-fall-le2i")
    assert fall["sites"] == ["meva_a", "chirla_b"]
    assert {s["name"] for s in filter_suites(suites, site="meva_a")} >= {"anomaly-fall-le2i"}
    assert "anomaly-fall-le2i" not in {s["name"] for s in filter_suites(suites, site="campus_gpu")}


def test_site_filter_does_not_hide_a_suite_asked_for_by_name():
    """A suite can still be run against a site it is not declared for, when named explicitly;
    sites only governs what is listed without being asked."""
    suites = load_suites(Path(__file__).resolve().parents[1] / "configs" / "suites")
    out = filter_suites(suites, names=["anomaly_fall_le2i"], site="campus_gpu")
    assert [s["name"] for s in out] == ["anomaly-fall-le2i"]


def test_suite_with_no_sites_declared_shows_on_every_site():
    suites = load_suites(Path(__file__).resolve().parents[1] / "configs" / "suites")
    orchestrator = {s["name"] for s in filter_suites(suites, site="campus_gpu")}
    assert "orchestrator-soundness" in orchestrator


def test_every_repository_pass_mark_says_why():
    """The Evaluation screen shows each pass mark with the reason it sits where it does."""
    for s in load_suites(Path(__file__).resolve().parents[1] / "configs" / "suites"):
        missing = set(s["pass_marks"]) - set(s["pass_mark_reasons"])
        assert not missing, f"{s['name']} has pass marks without a reason: {sorted(missing)}"


def test_a_reason_without_a_pass_mark_is_refused():
    with pytest.raises(SuiteError, match="without a pass mark"):
        suite("odd", "from_bundle", pass_mark_reasons={"false_alarms": "no mark here"})


def test_results_carry_the_pinned_versions_metrics(env):
    """Every metric's change against the pinned version can be shown, not only regressions."""
    ctx, tmp = env
    good = make_bundle(ctx, tmp, "1.0.0", 0.90)
    assert run_gate(ctx, "anomaly", "unusual_motion", good, suites=[suite("ok", "from_bundle")])["promoted"]
    better = make_bundle(ctx, tmp, "1.1.0", 0.95)
    run_gate(ctx, "anomaly", "unusual_motion", better, suites=[suite("ok", "from_bundle", pass_mark_reasons={"score": "why"})])
    newest = ctx.store.query("eval_run", limit=1, newest_first=True)[0]["results"][0]
    assert newest["baseline_version"] == good
    assert newest["baseline_metrics"]["score"] == pytest.approx(0.90)
    assert newest["pass_mark_reasons"] == {"score": "why"}


# Evaluators on tiny synthetic data


def tiny_onnx(path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    node = helper.make_node("Flatten", ["images"], ["embeddings"], axis=1)
    graph = helper.make_graph([node], "flat",
                              [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["N", 3, 8, 4])],
                              [helper.make_tensor_value_info("embeddings", TensorProto.FLOAT, ["N", 96])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)
    return path


def test_reid_retrieval_on_tiny_market(env):
    pytest.importorskip("onnxruntime")
    ctx, tmp = env
    root = tmp / "market"
    rng = np.random.default_rng(0)
    colours = {1: (200, 30, 30), 2: (30, 200, 30), 3: (30, 30, 200), 4: (200, 200, 30)}
    for split, cams in (("query", [1]), ("bounding_box_test", [2, 3])):
        (root / split).mkdir(parents=True)
        for pid, col in colours.items():
            for cam in cams:
                img = np.clip(np.array(col, float) + rng.normal(0, 8, (16, 8, 3)), 0, 255).astype(np.uint8)
                cv2.imwrite(str(root / split / f"{pid:04d}_c{cam}s1_000{cam}_01.jpg"), img)
    cv2.imwrite(str(root / "bounding_box_test" / "-1_c1s1_000000_00.jpg"), np.zeros((16, 8, 3), np.uint8))  # junk, ignored
    z = export_bundle(tmp / "reid_bundle", "reid", "appearance", "flat", {"model.onnx": tiny_onnx(tmp / "m.onnx")},
                      io={"input": "images", "output": "embeddings", "embedding_dim": 96},
                      preprocess={"input_size": [8, 4], "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25], "color": "RGB"},
                      calibration={"tau_accept": 0.9}, version="0.1.0")
    ctx.registry.import_bundle(z)
    s = normalise_suite({"name": "m", "module": "reid", "component": "appearance",
                         "evaluator": "parallax.pipelines.evaluation.evaluators.reid_retrieval",
                         "data": {"format": "market1501", "root": str(root)}, "selector": "latest",
                         "pass_marks": {"rank1": ">=0.99", "mAP": ">=0.99"}})
    r = run_suites(ctx, [s])["results"][0]
    assert r["status"] == "pass", r
    assert r["details"]["gallery"] == 8 and r["details"]["queries"] == 4
    assert r["metrics"]["frr"] == pytest.approx(0.0) and r["metrics"]["far"] < 0.5
    assert r["bundle_version"] == "0.1.0"


def test_anomaly_search_and_store_evaluators(env, tmp_path):
    ctx, tmp = env
    from parallax.pipelines.evaluation import evaluators as E

    csv_path = tmp / "scores.csv"
    csv_path.write_text("video,frame,score,label\nv1,0,0.1,0\nv1,1,0.4,0\nv1,2,0.35,1\nv1,3,0.8,1\n")
    out = E.anomaly_frame_auc(ctx, {"data": {"scores_csv": str(csv_path), "threshold": 0.5, "fps": 25}}, None)
    assert out["metrics"]["frame_auc"] == pytest.approx(0.75)
    assert out["metrics"]["recall"] == pytest.approx(0.5) and out["details"]["uses_bundle"] is False

    q = tmp / "q.jsonl"
    q.write_text(json.dumps({"query": "red shirt", "positives": ["t2"]}) + "\n" + json.dumps({"query": "blue bag", "positives": ["t9"]}) + "\n")
    out = E.search_recall(ctx, {"data": {"queries": str(q), "search_fn": "fake_evals.search_fn"}}, tmp)
    assert out["metrics"]["recall_at_1"] == pytest.approx(0.5) and out["metrics"]["mrr"] == pytest.approx(0.75)
    assert out["details"]["uses_bundle"] is True

    # Two people over two cameras and two days; person B is split across two ids on day two.
    day = 86400.0
    t0 = 1788000000.0
    rows = [("cam1", "A", "g1", t0, 20), ("cam2", "A", "g1", t0 + 60, 20), ("cam1", "B", "g2", t0 + 120, 10),
            ("cam1", "A", "g1", t0 + day, 20), ("cam2", "B", "g3", t0 + day + 60, 10)]
    for i, (cam, gt, gid, ts, n) in enumerate(rows):
        ctx.store.put("tracklet", f"{cam}:{i}:0", {"tracklet_id": f"{cam}:{i}:0", "camera_id": cam, "gt_identity": gt,
                                                     "global_id": gid, "start_ts": ts, "end_ts": ts + 5, "n_frames": n},
                      camera_id=cam, ts=ts, global_id=gid)
    out = E.mtmc_identity(ctx, {"data": {}}, None)
    m = out["metrics"]
    assert m["splits"] == 1 and m["merges"] == 0
    assert m["idf1"] == pytest.approx(2 * 70 / 160)  # IDTP = 60 (A to g1) + 10 (B to one of its ids)
    assert m["unknown_new_id_rate"] == pytest.approx(1.0)
    assert m["cross_day_consistency"] == pytest.approx(0.5)  # A keeps g1 on day two, B does not

    for i, (score, status) in enumerate([(0.2, "flagged"), (0.3, "escalated"), (0.6, "confirmed"), (0.8, "insufficient")]):
        ctx.store.put("event", f"e{i}", {"event_id": f"e{i}", "score": score, "status": status, "tier": 1, "ts_start": t0 + i},
                      ts=time.time(), status=status)
    ctx.store.put("case", "c1", {"case_id": "c1", "verdict": "insufficient", "claims": [], "explanation": []}, ts=time.time())
    ctx.store.put("correction", "k1", {"correction_id": "k1"}, ts=time.time())
    ctx.log.append("feed_dropped", "live", {"camera_id": "cam1"})
    out = E.live_monitors(ctx, {"data": {}}, None)["metrics"]
    assert out["escalation_rate"] == pytest.approx(0.5)
    assert out["score_drift"] == pytest.approx(0.7 - 0.25)
    assert out["corrections_per_case"] == pytest.approx(1.0) and out["dropped_feeds"] == 1

    ctx.store.put("case", "c2", {"case_id": "c2", "verdict": "confirmed", "claims": [], "explanation": [], "model": "scripted-offline-planner"}, ts=time.time())
    out = E.orchestrator_soundness(ctx, {"data": {}}, None)
    assert out["metrics"]["insufficient_rate"] == pytest.approx(1.0), "the scripted case is not counted"
    assert out["details"]["scripted_cases_excluded"] == 1 and out["metrics"]["cases"] == 1

    # A case run again on an intact log replaces the old one, which is counted but not scored.
    ctx.store.put("case", "c3", {"case_id": "c3", "verdict": "abnormal", "claims": [], "explanation": [], "model": "qwen3:1.7b",
                                 "superseded_by": "c4"}, ts=time.time())
    out = E.orchestrator_soundness(ctx, {"data": {}}, None)
    assert out["details"]["superseded_cases_excluded"] == 1 and out["metrics"]["cases"] == 1

    # Cases of the agent case suite are scored by that suite, not as live cases.
    ctx.store.put("case", "c5", {"case_id": "c5", "verdict": "normal", "claims": [], "explanation": [], "model": "qwen3:8b",
                                 "suite": {"id": "agent-suite-v1", "mode": "no_board", "ref": "S01"}}, ts=time.time())
    out = E.orchestrator_soundness(ctx, {"data": {}}, None)
    assert out["details"]["suite_cases_excluded"] == 1 and out["metrics"]["cases"] == 1


def test_cli_end_to_end(env, monkeypatch):
    typer = pytest.importorskip("typer")
    from typer.testing import CliRunner

    from parallax.cli.eval_cmd import eval_app

    ctx, tmp = env
    sdir = tmp / "suites"
    sdir.mkdir()
    (sdir / "a.yaml").write_text(yaml.safe_dump({"name": "flat", "module": "platform", "evaluator": "fake_evals.flat",
                                                 "pass_marks": {"score": "<=0.6"}}))
    site = tmp / "site.yaml"
    site.write_text(yaml.safe_dump({"store": {"url": f"sqlite:///{tmp}/cli.sqlite", "eventlog_path": str(tmp / "cli" / "log.jsonl"),
                                              "evidence_dir": str(tmp / "ev"), "artifacts_dir": str(tmp / "art")}}))
    runner = CliRunner()
    res = runner.invoke(eval_app, ["list", "--suites-dir", str(sdir)])
    assert res.exit_code == 0 and "flat" in res.output
    res = runner.invoke(eval_app, ["run", "--all", "--suites-dir", str(sdir), "--site", str(site), "--strict"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(eval_app, ["report", "latest", "--site", str(site)])
    assert res.exit_code == 0 and "# Evaluation run" in res.output



def test_a_site_id_runs_its_suites_and_writes_the_results_table(env, monkeypatch):
    """A1: one command per real site writes results/eval_<site>.json and one README row per site."""
    from typer.testing import CliRunner

    from parallax.cli import data_cmd
    from parallax.cli.eval_cmd import eval_app

    ctx, tmp = env
    sdir = tmp / "suites"
    sdir.mkdir()
    (sdir / "a.yaml").write_text(yaml.safe_dump({"name": "flat", "module": "platform", "evaluator": "fake_evals.flat",
                                                 "pass_marks": {"score": "<=0.6"}}))
    (sdir / "b.yaml").write_text(yaml.safe_dump({"name": "nodata", "module": "platform", "evaluator": "fake_evals.missing_data"}))
    (sdir / "c.yaml").write_text(yaml.safe_dump({"name": "rendered", "module": "platform", "evaluator": "fake_evals.crashes", "tags": ["synthetic"]}))
    site = tmp / "site_x.yaml"
    site.write_text(yaml.safe_dump({"site_id": "site_x", "store": {"url": f"sqlite:///{tmp}/x.sqlite", "eventlog_path": str(tmp / "x" / "log.jsonl"),
                                                                    "evidence_dir": str(tmp / "ev"), "artifacts_dir": str(tmp / "art")}}))
    index = tmp / "index.yaml"
    index.write_text(yaml.safe_dump({"site_x": str(site)}))
    monkeypatch.setattr(data_cmd, "SITE_INDEX", index)
    monkeypatch.chdir(tmp)
    (tmp / "results").mkdir()
    (tmp / "results" / "README.md").write_text("# Results\n\n## Agent\n\nkept\n")
    runner = CliRunner()
    for _ in range(2):
        res = runner.invoke(eval_app, ["run", "--all", "--suites-dir", str(sdir), "--site", "site_x"])
        assert res.exit_code == 0, res.output
    doc = json.loads((tmp / "results" / "eval_site_x.json").read_text())
    rows = doc["tables"][0]["rows"]
    assert next(r for r in rows if r[0] == "flat")[:5] == ["flat", "score", 0.5, "<=0.6", "pass"]
    assert any(r[0] == "nodata" and r[1] == "not scored" and "dataset not downloaded" in r[4] for r in rows)
    # A synthetic suite is not even run for a site's results, and the file says it was left out.
    assert not any(r[0] == "rendered" for r in rows) and any("rendered" in n for n in doc["notes"])
    readme = (tmp / "results" / "README.md").read_text()
    assert readme.count("| site_x |") == 1 and doc["run_id"] in readme and "kept" in readme

    # A site file that is not in the index is never written as results.
    other = tmp / "other.yaml"
    other.write_text(site.read_text().replace("site_x", "demo-like"))
    (tmp / "results" / "eval_site_x.json").unlink()
    assert runner.invoke(eval_app, ["run", "--all", "--suites-dir", str(sdir), "--site", str(other)]).exit_code == 0
    assert not list((tmp / "results").glob("eval_*.json"))


def test_kaggle_push_mocked(tmp_path, monkeypatch):
    from parallax.pipelines.data import kaggle as K

    rel = tmp_path / "rel"
    rel.mkdir()
    (rel / "release.json").write_text(json.dumps({"release_id": "rel-abc", "name": "parallax-demo", "allows_public_release": False}))
    (rel / "datasheet.md").write_text("# Datasheet")

    monkeypatch.setattr(K.shutil, "which", lambda name: None)
    with pytest.raises(K.KaggleError, match="pip install kaggle"):
        K.push_release(rel, "tamkeen/parallax-demo")

    monkeypatch.setattr(K.shutil, "which", lambda name: "/usr/bin/kaggle")
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "nokaggle"))
    with pytest.raises(K.KaggleError, match="credentials"):
        K.push_release(rel, "tamkeen/parallax-demo")

    monkeypatch.setenv("KAGGLE_USERNAME", "tamkeen")
    monkeypatch.setenv("KAGGLE_KEY", "x")
    calls = []

    class R:
        def __init__(self, code, out=""):
            self.returncode, self.stdout, self.stderr = code, out, ""

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[1:3] == ["datasets", "status"]:
            return R(1, "404 not found")
        return R(0, "Dataset created")

    monkeypatch.setattr(K.subprocess, "run", fake_run)
    with pytest.raises(K.KaggleError, match="public"):
        K.push_release(rel, "tamkeen/parallax-demo", public=True)
    with pytest.raises(K.KaggleError, match="slug"):
        K.push_release(rel, "not a slug")
    res = K.push_release(rel, "tamkeen/parallax-demo")
    assert res["action"] == "create" and calls[-1][:3] == ["/usr/bin/kaggle", "datasets", "create"]
    assert "--public" not in calls[-1]
    meta = json.loads((rel / "dataset-metadata.json").read_text())
    assert meta["id"] == "tamkeen/parallax-demo" and 6 <= len(meta["title"]) <= 50

    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: R(0, "ready") if cmd[2] == "status" else R(0, "ok"))
    assert K.push_release(rel, "tamkeen/parallax-demo")["action"] == "version"


def test_the_eval_run_api_route_runs_real_suites_not_a_stub(env):
    """The admin page's 'Run all suites' and 'Run selected' buttons post here; checks the whole
    path a browser takes: the job really runs the real suite runner in a background thread, is
    polled by job id, and its result is the same kind of summary run_suites itself returns."""
    from fastapi.testclient import TestClient

    from parallax.api.app import create_app

    ctx, tmp = env
    app = create_app(ctx, start_live=False)
    client = TestClient(app)

    r = client.post("/api/eval/run", json={"suites": ["companion-prior"]})
    assert r.status_code == 200
    job = r.json()
    assert job["status"] == "running" and job["kind"] == "eval" and job["label"] == "companion-prior"

    # The suite takes about 30 s on a laptop but can overrun 90 s on the shared PostgreSQL CI runner,
    # so the wait is generous; what is checked once it ends is unchanged.
    deadline = time.time() + 300
    while job["status"] == "running" and time.time() < deadline:
        time.sleep(1)
        job = client.get(f"/api/eval/jobs/{job['job_id']}").json()
    assert job["status"] == "done", job.get("error")
    result = job["result"]
    assert result["run_id"] and result["summary"]["total"] == 1
    # The run is really stored, the same as a CLI run would store it, not just handed back once.
    stored = ctx.store.get("eval_run", result["run_id"])
    assert stored is not None and stored["results"][0]["suite"] == "companion-prior"

    listed = client.get("/api/eval/jobs").json()
    assert any(j["job_id"] == job["job_id"] for j in listed)

    # A suite name that matches nothing is refused rather than silently running everything.
    assert client.post("/api/eval/run", json={"suites": ["not-a-real-suite"]}).status_code == 400
