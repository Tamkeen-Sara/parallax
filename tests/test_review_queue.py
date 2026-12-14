"""The review queue sampler (plan Task 2.2): shares, hidden gold, and a payload with no gold flag."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from parallax.pipelines.annotation.engine import run_task
from parallax.pipelines.annotation.event_record import build_record, scene_summary, track_summary
from parallax.pipelines.annotation.queue import SHARES, QueueError, build_queue, item_payload, register_gold
from parallax.pipelines.annotation.spec import parse_spec
from tests.test_annotation_engine import DEMO_SPEC, make_ctx

UPPER = ["shirt", "kameez", "jacket", "coat", "abaya"]


def records(n: int, seed: int = 1):
    rng = random.Random(seed)
    out, gold = [], {}
    for i in range(n):
        cam = f"cam0{rng.randint(1, 6)}"
        hour = rng.choice([8, 9, 10, 13, 17])
        value = rng.choice(UPPER) if rng.random() < 0.8 else "not_measured"
        t = track_summary(f"{cam}:{i}:{i}", cam, [(0, 0, 0, 30, 90), (1, 3, 0, 33, 90)], 5.0,
                          attributes={"upper_type": value} if value != "not_measured" else {})
        r = build_record("tracklet", [{"tracklet_id": t["tracklet_id"]}],
                         scene_summary(cam, "s", f"2026-09-17T{hour:02d}:00:00"), [t], "public", "s")
        if rng.random() < 0.3:
            r["tier1"] = {"label": rng.choice(UPPER)}
        out.append(r)
        gold[r["record_id"]] = rng.choice(UPPER)
    return out, gold


@pytest.fixture()
def queued(tmp_path):
    ctx = make_ctx(tmp_path)
    spec = parse_spec(DEMO_SPEC)
    recs, gold = records(300)
    run_task(ctx, spec, recs)
    items = sorted(ctx.store.query("annotation_item", limit=10_000), key=lambda r: r["item_id"])
    for it in items[:60]:
        register_gold(ctx, it["item_id"], gold[it["record_id"]], "test")
    return ctx, spec


def test_shares_and_hidden_gold_fraction(queued):
    ctx, spec = queued
    q = build_queue(ctx, [spec], size=120, seed=7)
    c = q["counts"]
    assert len(q["item_ids"]) == 120 and len(set(q["item_ids"])) == 120
    assert c["gold"] == 6, "five percent of the queue is hidden gold"
    rest = 120 - c["gold"]
    for k, share in SHARES.items():
        assert abs(c[k] / rest - share) <= 0.03, (k, c[k], rest)
    # Diversity spreads across camera and hour strata.
    private = ctx.store.get("review_queue_private", q["queue_id"])["reasons"]
    div = [i for i, why in private.items() if why == "diversity"]
    strata = {(ctx.store.get("event_record", ctx.store.get("annotation_item", i)["record_id"])["scene"]["camera_id"],
               ctx.store.get("event_record", ctx.store.get("annotation_item", i)["record_id"])["scene"]["hour"]) for i in div}
    assert len(strata) >= 15
    # Uncertain picks really are the least confident proposals.
    conf = lambda i: ctx.store.get("proposal", f"p-{i}")["confidence"]  # noqa: E731
    unc = [i for i, why in private.items() if why == "uncertainty"]
    assert max(conf(i) for i in unc) <= 0.6


def test_same_seed_same_queue_and_the_public_doc_has_no_reasons(queued):
    ctx, spec = queued
    a = build_queue(ctx, [spec], size=100, seed=3, name="a")
    b = build_queue(ctx, [spec], size=100, seed=3, name="b")
    assert a["item_ids"] == b["item_ids"]
    public = ctx.store.get("review_queue", a["queue_id"])
    assert set(public) == {"queue_id", "name", "tasks", "item_ids", "seed", "created_at", "site_id"}
    assert "gold" not in json.dumps(public)


def test_payload_carries_no_gold_flag_reason_or_status(queued):
    ctx, spec = queued
    q = build_queue(ctx, [spec], size=100, seed=1)
    private = ctx.store.get("review_queue_private", q["queue_id"])["reasons"]
    gold_item = next(i for i, why in private.items() if why == "gold")
    normal_item = next(i for i, why in private.items() if why != "gold")
    for cond in ("A", "B", "C"):
        pg = item_payload(ctx, spec, gold_item, cond, position=1)
        pn = item_payload(ctx, spec, normal_item, cond, position=2)
        assert set(pg) == set(pn), "a gold item must look exactly like any other"
        text = json.dumps(pg).lower()
        for banned in ("gold", "hidden", "uncertainty", "diversity", "disagreement", "route", "status", "awaiting"):
            assert banned not in text, (cond, banned)
    assert "proposal" not in item_payload(ctx, spec, normal_item, "A") and "judge" not in item_payload(ctx, spec, normal_item, "A")
    assert "proposal" in item_payload(ctx, spec, normal_item, "B") and "judge" not in item_payload(ctx, spec, normal_item, "B")
    assert {"proposal", "judge"} <= set(item_payload(ctx, spec, normal_item, "C"))


def test_empty_pool_is_an_error(tmp_path):
    with pytest.raises(QueueError, match="no items"):
        build_queue(make_ctx(tmp_path), [parse_spec(DEMO_SPEC)], size=10)


def test_condition_a_hides_model_scores_from_the_evidence(tmp_path):
    from parallax.pipelines.annotation.spec import load_spec
    from tests.test_annotation_engine import pair_record

    ctx = make_ctx(tmp_path)
    spec = load_spec(Path(__file__).resolve().parents[1] / "configs/annotation/tasks/identity_pair.yaml")
    rec = pair_record(1, 0.9)
    run_task(ctx, spec, [rec])
    iid = f"identity_pair:{rec['record_id']}"
    assert "pair.similarity" not in item_payload(ctx, spec, iid, "A")["evidence"]
    assert "pair.gap_s" in item_payload(ctx, spec, iid, "A")["evidence"]
    assert "pair.similarity" in item_payload(ctx, spec, iid, "B")["evidence"]
