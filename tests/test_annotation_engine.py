"""The annotation engine (plan Task 1.7): specs, Event Records, proposers, judges, routing, reviews,
measurement, refinement, releases and the public-only Kaggle path. CPU only, no network."""

from __future__ import annotations

import json
import random
import socket
from pathlib import Path

import httpx
import pytest
import yaml

from parallax.core.config import Settings, StoreConfig
from parallax.core.context import Context
from parallax.orchestrator.llm import EgressRefused
from parallax.pipelines.annotation.adapt import rank_fields
from parallax.pipelines.annotation.backends import (CampusDataRefused, OpenAICompatBackend, RecordedBackend,
                                                    check_location, parse_reply)
from parallax.pipelines.annotation.engine import final_label_of, run_task, submit_review
from parallax.pipelines.annotation.event_record import build_record, get_field, scene_summary, track_summary
from parallax.pipelines.annotation.kaggle_batch import answer_batch, export_batch
from parallax.pipelines.annotation.refine import classify_reviews, propose_changes
from parallax.pipelines.annotation.release import ReleaseError, build_label_release, read_label_release
from parallax.pipelines.annotation.spec import SpecError, load_spec, load_specs, parse_spec
from parallax.pipelines.annotation.study import measure_task, simulate_task_review

ROOT = Path(__file__).resolve().parents[1]
UPPER = ["shirt", "t_shirt", "kameez", "kurta", "jacket", "sweater", "coat", "abaya", "other"]


def make_ctx(tmp: Path) -> Context:
    s = Settings(store=StoreConfig(url=f"sqlite:///{tmp}/db.sqlite", evidence_dir=str(tmp / "ev"),
                                   eventlog_path=str(tmp / "log.jsonl"), artifacts_dir=str(tmp / "art")))
    return Context.from_settings(s)


def tracklet_record(i: int, value: str, data_class: str = "public") -> dict:
    tid = f"cam0{i % 3 + 1}:{i}:{i * 10}"
    t = track_summary(tid, f"cam0{i % 3 + 1}", [(0.0, 10, 10, 40, 110), (0.5, 12, 10, 42, 110), (1.0, 14, 10, 44, 110)], 5.0,
                      attributes={"upper_type": value, "upper_colour": "red"})
    return build_record("tracklet", [{"tracklet_id": tid, "start_s": 0.0, "end_s": 1.0}],
                        scene_summary(t["camera_id"], "demo", "2026-09-17T09:00:00"), [t], data_class, "demo")


DEMO_SPEC = {
    "name": "demo_attribute", "module": "search", "unit": "tracklet", "label_type": "attributes",
    "attribute": "upper_type", "schema_version": "0.1", "requires": ["tracks[].attributes"],
    "proposer": {"backend": "rule", "rule": "attribute_from_record", "params": {"attribute": "upper_type"}},
    "judge": {"rules": ["track_geometry", "time_order"]}, "routing": {"mode": "always_human"},
    "view": "attribute", "quality": ["proposer_accuracy", "final_kappa"],
}


@pytest.fixture()
def demo(tmp_path):
    """A task added from a spec file alone, with 120 records whose stage 1 attribute is right 70 percent of the time."""
    spec_path = tmp_path / "demo_attribute.yaml"
    spec_path.write_text(yaml.safe_dump(DEMO_SPEC))
    rng = random.Random(4)
    records, gold = [], {}
    for i in range(120):
        truth = rng.choice(UPPER)
        shown = truth if rng.random() < 0.7 else rng.choice([u for u in UPPER if u != truth])
        r = tracklet_record(i, shown)
        records.append(r)
        gold[r["record_id"]] = truth
    return make_ctx(tmp_path), load_spec(spec_path), records, gold


def test_new_task_from_a_spec_only_runs_through_the_simulated_annotator(demo, tmp_path):
    ctx, spec, records, gold = demo
    res = run_task(ctx, spec, records)
    assert res["counts"]["items"] == 120 and res["counts"]["awaiting_review"] == 120
    counts = simulate_task_review(ctx, spec, gold, error_rate=0.0, seed=1)
    assert sum(counts.values()) == 120
    m = measure_task(ctx, spec, gold)
    assert m["final_gold_accuracy"] == 1.0 and m["final_kappa"] == 1.0
    assert abs(m["proposer_accuracy"] - sum(r["tracks"][0]["attributes"]["upper_type"] == gold[r["record_id"]] for r in records) / 120) < 1e-9
    assert m["actions"]["edited"] == round((1 - m["proposer_accuracy"]) * 120)
    assert m["error_taxonomy"] == {"attribute_error": m["actions"]["edited"]}
    # Every step is in the hash-chained log, and the chain verifies.
    assert len(ctx.log.records(kind="annotation.item")) == 120 and len(ctx.log.records(kind="annotation.review")) == 120
    assert ctx.log.verify()["ok"]


def test_every_label_carries_its_event_record_and_fields(demo, tmp_path):
    ctx, spec, records, gold = demo
    run_task(ctx, spec, records)
    simulate_task_review(ctx, spec, gold, error_rate=0.1, seed=2)
    rel = build_label_release(ctx, [spec], tmp_path / "rel")
    back = read_label_release(rel["dir"])
    assert back["datasheet"]["release_id"] == rel["release_id"] and back["labels"]
    ids = {r["record_id"] for r in records}
    for lab in back["labels"]:
        assert lab["event_record_id"] in ids
        assert "tracks[].attributes" in lab["derived_from"]
        assert lab["type"] == "attributes" and lab["module"] == "search"
    assert (Path(rel["dir"]) / "exports" / "search.jsonl").exists()
    # The same decisions give the same release id; a changed file is caught.
    assert build_label_release(ctx, [spec], tmp_path / "rel2")["release_id"] == rel["release_id"]
    p = Path(rel["dir"]) / "labels.jsonl"
    p.write_text(p.read_text().replace("shirt", "coat", 1))
    with pytest.raises(ReleaseError, match="does not match"):
        read_label_release(rel["dir"])


def test_engine_makes_no_outbound_network_call(demo, monkeypatch):
    ctx, spec, records, gold = demo
    calls = []
    monkeypatch.setattr(httpx, "post", lambda *a, **k: calls.append(a) or (_ for _ in ()).throw(RuntimeError("network")))
    real_connect = socket.socket.connect

    def guarded(self, addr):
        if isinstance(addr, tuple) and addr[0] not in ("127.0.0.1", "localhost", "::1"):
            calls.append(addr)
            raise RuntimeError("outbound connection attempted")
        return real_connect(self, addr)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    run_task(ctx, spec, records)
    simulate_task_review(ctx, spec, gold, 0.1, seed=3)
    measure_task(ctx, spec, gold)
    assert calls == []
    # A model step pointed outside the lab is refused for campus records before any request.
    campus = tracklet_record(999, "shirt", data_class="campus")
    with pytest.raises(EgressRefused):
        OpenAICompatBackend("https://api.example.com/v1").run(spec.proposer, {}, campus, UPPER)
    assert calls == []


def test_spec_rules_are_enforced():
    bad = {**DEMO_SPEC, "name": "x", "label_type": "anomaly", "unit": "clip", "view": "event_clip",
           "routing": {"mode": "auto_accept", "max_false_accept": 0.5}}
    bad.pop("attribute")
    with pytest.raises(SpecError, match="never accepted automatically"):
        parse_spec(bad)
    with pytest.raises(SpecError, match="max_false_accept"):
        parse_spec({**DEMO_SPEC, "routing": {"mode": "auto_accept"}})
    with pytest.raises(SpecError, match="not allowed"):
        parse_spec({**DEMO_SPEC, "classes": ["robe"]})
    assert set(load_specs(ROOT / "configs" / "annotation" / "tasks")) >= {
        "identity_pair", "event_anomaly", "event_anomaly_vlm", "attribute_coverage_level", "attribute_outer_layer",
        "search_description", "unknown_cluster"}


def pair_record(i: int, sim: float, co: bool = False, gap: float = 120.0) -> dict:
    a = track_summary(f"cam01:{i}:0", "cam01", [(0, 0, 0, 30, 90), (1, 2, 0, 32, 90)], 5.0)
    b = track_summary(f"cam02:{i}:0", "cam02", [(0, 0, 0, 30, 90), (1, 2, 0, 32, 90)], 5.0)
    pair = {"similarity": sim, "gap_s": 0.0 if co else gap, "same_camera": False, "co_occurring": co, "overlap_s": 1.0 if co else 0.0}
    return build_record("tracklet_pair", [{"tracklet_id": a["tracklet_id"]}, {"tracklet_id": b["tracklet_id"]}],
                        scene_summary("cam01", "chirla", None), [a, b], "public", "chirla", pair=pair)


def test_identity_pairs_route_by_measured_false_accept(tmp_path):
    ctx = make_ctx(tmp_path)
    spec = load_spec(ROOT / "configs" / "annotation" / "tasks" / "identity_pair.yaml")
    recs = [pair_record(1, 0.95), pair_record(2, 0.95, co=True), pair_record(3, 0.3)]
    res = run_task(ctx, spec, recs)
    assert res["counts"]["auto_accepted"] == 0, "nothing auto accepts before the judge is measured"
    j = ctx.store.get("judgement", f"j-identity_pair:{recs[1]['record_id']}")
    assert j["verdict"] == "reject" and j["rules_failed"][0]["rule"] == "co_occurrence"
    ctx.store.put("judge_eval", "identity_pair@1", {"task": "identity_pair", "false_accept_rate": 0.01}, ts=1.0, status="identity_pair")
    recs2 = [pair_record(4, 0.97), pair_record(5, 0.97, co=True), pair_record(6, 0.74)]
    res2 = run_task(ctx, spec, recs2)
    assert res2["counts"]["auto_accepted"] == 1
    assert final_label_of(ctx, f"identity_pair:{recs2[0]['record_id']}") == ("same", "auto")


def test_reviews_adjudication_and_refinement(demo, tmp_path):
    ctx, spec, records, gold = demo
    run_task(ctx, spec, records[:10])
    iid = f"demo_attribute:{records[0]['record_id']}"
    submit_review(ctx, spec, iid, "ann1", "edited", "coat", 9.0)
    submit_review(ctx, spec, iid, "ann2", "edited", "jacket", 7.0)
    submit_review(ctx, spec, iid, "adj", "edited", "coat", 3.0, adjudication=True)
    assert final_label_of(ctx, iid) == ("coat", "adjudication")
    with pytest.raises(Exception, match="final label"):
        submit_review(ctx, spec, iid, "ann1", "edited", "robe")
    rows = classify_reviews(ctx, spec)["rows"]
    assert {r["category"] for r in rows} == {"attribute_error"}
    out = propose_changes(ctx, spec, tmp_path / "refine.jsonl", min_count=1)
    assert out and all(o["status"] == "proposed" and o["approved_by"] is None for o in out)


def test_kaggle_path_is_public_only_and_answers_replay(demo, tmp_path, monkeypatch):
    ctx, _, records, gold = demo
    spec_raw = {**DEMO_SPEC, "name": "demo_vlm", "proposer": {"backend": "transformers", "model": "Qwen/Qwen3-VL-4B-Instruct",
                                                              "prompt": "attribute_proposer.txt", "params": {"attribute": "upper_type"}}}
    sp = tmp_path / "demo_vlm.yaml"
    sp.write_text(yaml.safe_dump(spec_raw))
    spec = load_spec(sp)
    with pytest.raises(CampusDataRefused):
        export_batch([spec], records[:3] + [tracklet_record(500, "coat", "campus")], tmp_path / "b0",
                     prompt_dir=ROOT / "configs" / "annotation" / "prompts")
    batch = export_batch([spec], records[:20], tmp_path / "batch", prompt_dir=ROOT / "configs" / "annotation" / "prompts")
    assert batch["records"] == 20 and batch["data_class"] == "public"

    class FakeVLM:
        def run(self, step, view, record, labels, role="proposer", images=None, task=""):
            return {"label": record["tracks"][0]["attributes"]["upper_type"], "reason": "fake", "confidence": 0.9}

    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    counts = answer_batch(batch["dir"], tmp_path / "answers.jsonl", backend=FakeVLM())
    assert counts == {"proposer": 20, "judge": 0, "refused": 0, "skipped_done": 0}
    with pytest.raises(CampusDataRefused):
        check_location(tracklet_record(501, "coat", "campus"))
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")
    rec = RecordedBackend.from_jsonl(tmp_path / "answers.jsonl")
    res = run_task(ctx, spec, records[:20], backends={"proposer": rec})
    assert res["counts"]["items"] == 20
    p = ctx.store.get("proposal", f"p-demo_vlm:{records[0]['record_id']}")
    assert p["reason"] == "fake" and p["proposer"]["backend"] == "transformers"


def test_clip_records_from_a_data_release_feed_the_anomaly_task(tmp_path):
    from parallax.pipelines.annotation.records import clip_records_from_release
    from parallax.pipelines.data import run_data_pipeline
    from tests.test_data_pipeline import make_video

    vids = tmp_path / "v"
    vids.mkdir()
    make_video(vids / "a.mp4", seed=1, speed=6)
    m = {"name": "pub", "videos": [{"path": str(vids / "a.mp4"), "site": "S", "camera_id": "cam01", "consent": "public_dataset",
                                     "licence": "test", "allowed_uses": ["research"], "start_time": "2026-09-17T09:00:00+05:00"}],
         "segment": {"clip_seconds": 2.0, "min_clip_seconds": 0.5},
         "annotate": {"annotator": "motion", "events": {"fast_speed_px_s": 20.0, "loiter_seconds": 100}}}
    mp = tmp_path / "m.yaml"
    mp.write_text(yaml.safe_dump(m))
    res = run_data_pipeline(None, mp, tmp_path / "out", stages="ingest,gate,segment,split,annotate")
    recs = clip_records_from_release(res["dir"])
    assert recs and all(r["data_class"] == "public" and r["unit"]["kind"] == "clip" for r in recs)
    assert any(r["tracks"] for r in recs)
    ctx = make_ctx(tmp_path)
    spec = load_spec(ROOT / "configs" / "annotation" / "tasks" / "event_anomaly.yaml")
    out = run_task(ctx, spec, recs)
    assert out["counts"]["awaiting_review"] == len(recs) and out["counts"]["auto_accepted"] == 0


def test_backward_inference_finds_the_separating_field(demo):
    _, _, records, _ = demo
    # When the label is exactly the stage 1 attribute, that attribute explains all the variance.
    gold = {r["record_id"]: r["tracks"][0]["attributes"]["upper_type"] for r in records[:20]}
    ranked = rank_fields(records[:20], gold)
    assert ranked[0] == ("tracks[].attributes.upper_type", 1.0)
    # Speed decides running against normal, and is ranked first among the motion fields.
    recs, gold2 = [], {}
    for i in range(12):
        fast = i % 2 == 0
        dx = 60 if fast else 2
        t = track_summary(f"cam01:{i}:0", "cam01", [(0.0, 0, 0, 30, 90), (1.0, dx, 0, dx + 30, 90)], 5.0)
        r = build_record("clip", [{"clip_id": f"c{i}"}], scene_summary("cam01", "s", None), [t], "public", "s")
        recs.append(r)
        gold2[r["record_id"]] = "running" if fast else "normal"
    top = rank_fields(recs, gold2)[0]
    assert top[0] in ("tracks[].median_speed_px_s", "tracks[].path_len_px", "tracks[].displacement_px") and top[1] == 1.0


def test_parse_reply_and_field_paths():
    assert parse_reply('Sure. ```{"label": "coat", "reason": "long", "confidence": 2}```', "label", ["coat", "shirt"]) == \
        {"label": "coat", "reason": "long", "confidence": 1.0}
    assert parse_reply("I think it is a robe", "label", ["coat"])["label"] == "unsure"
    assert parse_reply('{"label": "a man in a red kameez"}', "label", [])["label"] == "a man in a red kameez"
    r = tracklet_record(1, "coat")
    assert get_field(r, "tracks[].attributes") == [{"upper_type": "coat", "upper_colour": "red"}]
    assert get_field(r, "scene.hour") == 9


def test_loitering_is_switched_off_for_a_camera_whose_baseline_says_zero():
    from parallax.pipelines.annotation.rules import anomaly_from_motion

    view = {"tracks[].duration_s": [400.0], "tracks[].median_speed_px_s": [1.0]}
    seated = anomaly_from_motion({**view, "scene.baseline": {"loiter_seconds": 0}}, {}, ["loitering", "running"])
    assert seated["label"] != "loitering", "a classroom camera must never call a seated person a loiterer"
    corridor = anomaly_from_motion({**view, "scene.baseline": {"loiter_seconds": 60}}, {}, ["loitering", "running"])
    assert corridor["label"] == "loitering"


def test_one_failed_model_call_does_not_end_the_run_and_the_item_is_left_for_the_next_run(tmp_path):
    from parallax.pipelines.annotation.backends import Backend, BackendError
    from parallax.pipelines.annotation.engine import run_task
    from tests.test_review_queue import records

    class FlakyBackend(Backend):
        name = "flaky"

        def __init__(self):
            self.calls = 0

        def run(self, step, view, record, labels, role="proposer", images=None, task=""):
            self.calls += 1
            if self.calls == 2:
                raise BackendError("the model server did not answer after 3 tries")
            return {"label": labels[0], "reason": "test", "confidence": 0.9}

    ctx = make_ctx(tmp_path)
    spec = parse_spec(DEMO_SPEC)
    recs, _gold = records(4, seed=3)
    res = run_task(ctx, spec, recs, {"proposer": FlakyBackend()})
    assert res["counts"]["failed"] == 1 and res["counts"]["items"] == 3, "the other three items are made"
    again = run_task(ctx, spec, recs, {"proposer": FlakyBackend()})
    assert again["counts"]["skipped_existing"] == 3 and again["counts"]["items"] == 1, "a second run only does the item that failed"
    assert ctx.log.records(kind="annotation.model_call_failed")
