"""The attire analysis (Task 2.12): tags, the periodic report, the admin endpoint, the stress test and the decision code scan."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from parallax.api.auth import ROUTE_ROLES, allowed_roles
from parallax.core.config import Settings
from parallax.core.context import Context
from parallax.pipelines.evaluation.attire import (
    AttireAnalysis,
    build_report,
    diff_ci,
    ingest_attribute_labels,
    mask_face_and_hair,
    set_tag,
    stratum_of,
    stress_test,
    wilson,
)

ROOT = Path(__file__).resolve().parents[1]
MARKET = Path("D:/parallax/parallax/data/market1501")


def make_ctx(tmp_path, interval=30.0):
    s = Settings(
        site="t",
        strict_models=False,
        data_class="public",
        store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "ev"), "eventlog_path": str(tmp_path / "log.jsonl"), "artifacts_dir": str(tmp_path / "a")},
        analysis={"interval_minutes": interval},
    )
    return Context.from_settings(s)


def add_tracklet(ctx, i, ts, verdict, route, gid=None, gt=None, rel=0.8, app=0.7, gait=None):
    tid = f"cam01:{i}:{i}"
    ident = {"verdict": verdict, "reliability": rel, "channels": {"route": route, "appearance": app, "gait": gait}}
    ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam01", "start_ts": ts, "end_ts": ts + 5, "n_frames": 20, "global_id": gid, "verdict": verdict, "gt_identity": gt, "attributes": {"identity": ident}}, camera_id="cam01", ts=ts, global_id=gid, status=verdict)
    return tid


def populate(ctx, n=40, t0=1_000_000.0):
    """Concealing tracklets abstain far more often than open attire ones, by construction (synthetic)."""
    rng = np.random.default_rng(0)
    for i in range(n):
        concealing = i % 2 == 0
        abstain = rng.random() < (0.6 if concealing else 0.1)
        verdict = "ambiguous" if abstain else "known"
        tid = add_tracklet(ctx, i, t0 + i * 20.0, verdict, "abstain" if abstain else "appearance", gid=None if abstain else f"P{i % 5}", gt=f"person{i % 5}", rel=0.3 if concealing else 0.8, app=None if abstain else 0.8, gait=None)
        if i % 10 != 9:  # a tenth of the tracklets carry no tag
            set_tag(ctx, tid, "full" if concealing else "open", "annotator")
    return t0


def test_tags_follow_coverage_level_and_a_proposal_never_replaces_a_label(tmp_path):
    ctx = make_ctx(tmp_path)
    t = set_tag(ctx, "cam01:1:1", "full", "annotator")
    assert t["concealing"] is True and t["source"] == "annotator"
    again = set_tag(ctx, "cam01:1:1", "open", "proposal", confidence=0.99)
    assert again["concealing"] is True and again["source"] == "annotator"
    p = set_tag(ctx, "cam01:2:2", "partial", "proposal", confidence=0.6)
    assert p["concealing"] is False and p["source"] == "proposal"
    assert stratum_of(p, 0.8) == "unknown"  # a weak proposal does not count
    assert stratum_of(set_tag(ctx, "cam01:3:3", "full", "proposal", confidence=0.9), 0.8) == "concealing"
    assert stratum_of(None, 0.8) == "unknown"


def test_attribute_labels_become_annotator_tags(tmp_path):
    ctx = make_ctx(tmp_path)
    n = ingest_attribute_labels(ctx, [{"type": "attributes", "source": {"tracklet_id": "cam01:9:9"}, "attributes": {"coverage_level": "full"}, "produced_by": {"kind": "human"}}, {"type": "attributes", "source": {"tracklet_id": "cam01:8:8"}, "attributes": {"upper_colour": "red"}}])
    assert n == 1 and ctx.store.get("attire_tag", "cam01:9:9")["concealing"] is True


def test_strata_have_different_abstention_rates_with_intervals(tmp_path):
    ctx = make_ctx(tmp_path)
    t0 = populate(ctx)
    rep = build_report(ctx, t0, t0 + 800)
    s = rep["cumulative"]["strata"]
    assert s["concealing"]["tracklets"] > 0 and s["open"]["tracklets"] > 0 and s["unknown"]["tracklets"] > 0
    a, b = s["concealing"]["abstention_rate"], s["open"]["abstention_rate"]
    assert a["value"] > b["value"]
    assert a["low"] <= a["value"] <= a["high"]
    assert s["concealing"]["mean_reliability"]["value"] < s["open"]["mean_reliability"]["value"]
    assert rep["cumulative"]["unknown_tag_share"] == pytest.approx(0.1)
    d = rep["cumulative"]["concealing_minus_open"]["abstention_rate"]
    assert d["diff"] > 0 and "low" in d and "high" in d
    assert "no public dataset has full face and body concealment" in rep["limit_note"].lower()


def test_accuracy_and_wrong_id_rate_use_gold_where_it_exists(tmp_path):
    ctx = make_ctx(tmp_path)
    for i in range(10):
        tid = add_tracklet(ctx, i, 1000 + i * 10, "known", "appearance", gid=f"P{i % 2}", gt=f"person{i % 2}")
        set_tag(ctx, tid, "open", "annotator")
    bad = add_tracklet(ctx, 99, 1200, "known", "appearance", gid="P0", gt="person1")  # a wrong id
    set_tag(ctx, bad, "open", "annotator")
    ungold = add_tracklet(ctx, 100, 1300, "known", "appearance", gid="P1", gt=None)
    set_tag(ctx, ungold, "open", "annotator")
    st = build_report(ctx, 900, 1400)["cumulative"]["strata"]["open"]
    assert st["gold_tracklets"] == 11 and st["tracklets"] == 12
    assert st["wrong_id_rate"]["k"] == 1 and st["wrong_id_rate"]["n"] == 11
    assert st["accuracy"]["k"] == 10


def test_the_job_reports_every_interval_of_site_time_and_logs_it(tmp_path):
    ctx = make_ctx(tmp_path, interval=30.0)
    job = AttireAnalysis(ctx)
    t0 = 5_000_000.0
    populate(ctx, t0=t0)
    fired = []
    for minute in range(0, 95):  # frame times during a replay, one per site minute
        r = job.tick(t0 + minute * 60.0)
        if r:
            fired.append(minute)
    assert fired == [30, 60, 90]
    docs = ctx.store.query("analysis_report", status="attire")
    assert len(docs) == 3 and all(d["interval_minutes"] == 30.0 for d in docs)
    assert any(r["kind"] == "analysis_report" for r in ctx.log.records())
    assert job.tick(t0 + 95 * 60, force=True) is not None  # the end of a recording closes the window


def test_a_zero_interval_turns_the_job_off(tmp_path):
    ctx = make_ctx(tmp_path, interval=0.0)
    job = AttireAnalysis(ctx)
    assert job.tick(0.0) is None and job.tick(10_000.0) is None and job.tick(20_000.0, force=True) is None


def test_the_admin_endpoint_serves_reports_and_is_admin_only(tmp_path):
    ctx = make_ctx(tmp_path)
    populate(ctx)
    AttireAnalysis(ctx).report(1_000_000.0, 1_000_800.0)
    from parallax.api.app import create_app

    app = create_app(ctx, start_live=False)
    body = TestClient(app).get("/api/analysis/attire").json()
    assert len(body["reports"]) == 1 and "limit_note" in body
    assert allowed_roles("/api/analysis/attire", "GET") == ()  # empty means administrators only
    assert any(p == "/api/analysis" for p, _, _ in ROUTE_ROLES)


DECISION_CODE = ["parallax/modules", "parallax/live", "parallax/perception", "parallax/orchestrator", "parallax/api", "parallax/core", "parallax/alerts"]
# The only decision folder file allowed to name the stratum is the schema that derives it.
ALLOWED = {"parallax/core/labels.py"}
FORBIDDEN = re.compile(r"concealing|attire_tag|analysis_report|pipelines\.evaluation\.attire\.(set_tag|stratum_of)", re.IGNORECASE)


def test_decision_code_never_touches_the_tag_or_its_documents():
    hits = []
    for folder in DECISION_CODE:
        for p in (ROOT / folder).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if rel in ALLOWED:
                continue
            text = p.read_text(encoding="utf-8")
            for m in FORBIDDEN.finditer(text):
                hits.append(f"{rel}: {m.group(0)}")
    # The API route and the runtime hook may name the report kind and the neutral job, never the tag.
    hits = [h for h in hits if not (h.startswith("parallax/api/app.py") and "analysis_report" in h)]
    assert not hits, f"decision code reaches the attire tag: {hits}"


def test_the_runtime_only_calls_the_neutral_job():
    runtime = (ROOT / "parallax/live/runtime.py").read_text(encoding="utf-8")
    assert "AttireAnalysis" in runtime and "concealing" not in runtime.lower()


def test_statistics_helpers():
    p, lo, hi = wilson(5, 10)
    assert p == 0.5 and 0.2 < lo < 0.5 < hi < 0.8
    assert np.isnan(wilson(0, 0)[0])
    d = diff_ci(60, 100, 10, 100)
    assert d["diff"] == pytest.approx(0.5) and d["significant"]
    assert diff_ci(1, 0, 1, 5) is None


# The controlled stress test.

def test_mask_covers_only_the_head_region():
    img = np.full((128, 64, 3), 200, np.uint8)
    m = mask_face_and_hair(img, 0.25)
    assert (m[:32] == 0).all() and (m[32:] == 200).all() and (img == 200).all()


class ColourEmbedder:
    """A weight-free stand-in embedder for the unit test: per-stripe mean colour."""

    name = "stripes"

    def embed(self, crops):
        out = []
        for c in crops:
            c = cv2.resize(c, (16, 48)).astype(np.float32)
            out.append(np.concatenate([c[i * 8:(i + 1) * 8].mean(axis=(0, 1)) for i in range(6)]))
        return np.asarray(out)


def test_stress_test_reports_appearance_degradation_and_states_the_gait_limit():
    rng = np.random.default_rng(1)
    images = []
    for pid in range(6):
        base = rng.integers(40, 220, 3)
        for _ in range(3):
            img = np.zeros((128, 64, 3), np.uint8)
            img[:] = np.clip(base + rng.integers(-8, 8, 3), 0, 255)
            img[:28] = (60, 60, 200)  # a head region whose colour is shared by everyone, so masking removes it
            images.append((f"p{pid}", img))
    res = stress_test(images, ColourEmbedder())
    app = res["channels"]["appearance"]
    assert app["measured"] and 0.0 <= app["rank1_masked"] <= 1.0 and app["rank1_drop"] == pytest.approx(app["rank1_intact"] - app["rank1_masked"])
    assert res["channels"]["gait"]["measured"] is False
    assert "No public dataset" in res["limit_note"]


@pytest.mark.skipif(not (MARKET / "bounding_box_test").exists(), reason="Market-1501 is not available here")
def test_stress_test_on_public_market1501_images():
    from parallax.modules.reid.embedders import HistogramEmbedder

    files = sorted((MARKET / "bounding_box_test").glob("*.jpg"))
    by: dict[str, list[Path]] = {}
    for f in files:
        pid = f.name.split("_")[0]
        if pid not in ("-1", "0000"):
            by.setdefault(pid, []).append(f)
    people = [p for p, v in sorted(by.items()) if len(v) >= 3][:25]
    images = [(p, cv2.imread(str(f))) for p in people for f in by[p][:3]]
    assert all(i is not None for _, i in images)
    res = stress_test(images, HistogramEmbedder())
    app = res["channels"]["appearance"]
    assert res["people"] == 25 and res["probes"] == 50
    assert app["self_similarity_intact_vs_masked"] <= 1.0
    # Masking a fifth of the crop cannot make the channel better at finding the right person.
    assert app["true_match_score_masked"] <= app["true_match_score_intact"] + 1e-6
