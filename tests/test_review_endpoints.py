"""The annotation review endpoints and study instrumentation (plan Task 2.3), driven over HTTP."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from parallax.api.account_routes import account_router
from parallax.api.annotation_routes import annotation_router
from parallax.api.auth import create_user
from parallax.core.privacy import blur_heads
from parallax.pipelines.annotation.engine import run_task
from parallax.pipelines.annotation.queue import build_queue, register_gold
from parallax.pipelines.annotation.review_service import EXPORT_COLUMNS, active_seconds, create_study
from parallax.pipelines.annotation.spec import parse_spec
from tests.test_annotation_engine import DEMO_SPEC, make_ctx
from tests.test_review_queue import records

PASSWORD = "correct horse battery"


@pytest.fixture()
def env(tmp_path):
    ctx = make_ctx(tmp_path)
    spec = parse_spec({**DEMO_SPEC, "allow_reveal": False})
    recs, gold = records(60, seed=5)
    # Give each tracklet a stored crop so the media endpoint has something to blur.
    for r in recs:
        tid = r["unit"]["refs"][0]["tracklet_id"]
        img = np.full((120, 48, 3), 90, np.uint8)
        img[:30] = 250  # a bright "head" region at the top of the crop
        ref = f"thumbs/{tid.replace(':', '_')}.jpg"
        ctx.store.save_image(ref, img)
        ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": tid.split(":")[0], "thumb_ref": ref,
                                        "start_ts": 0.0, "end_ts": 1.0, "n_frames": 5})
    run_task(ctx, spec, recs)
    items = sorted(ctx.store.query("annotation_item", limit=1000), key=lambda r: r["item_id"])
    for it in items[:6]:
        register_gold(ctx, it["item_id"], gold[it["record_id"]], "test")
    q = build_queue(ctx, [spec], size=40, seed=2)
    study = create_study(ctx, q["queue_id"], ["ann01", "ann02", "ann03"], seed=11, double_fraction=0.3)
    for p, roles in (("ann01", ["annotator"]), ("ann02", ["annotator"]), ("ann03", ["annotator"]),
                     ("adj01", ["adjudicator"]), ("boss", ["admin"])):
        create_user(ctx, p, PASSWORD, roles)
    app = FastAPI()
    app.include_router(account_router(ctx))
    app.include_router(annotation_router(ctx, specs={spec.name: spec}, export_dir=str(tmp_path / "exports")))
    client = TestClient(app)

    def login(p: str) -> dict:
        tok = client.post("/api/auth/login", json={"pseudonym": p, "password": PASSWORD}).json()["token"]
        return {"Authorization": f"Bearer {tok}"}

    return ctx, spec, study, gold, client, login, q


def drive(client, headers, study_id, gold_of, label_space, error=None):
    """A keyboard-driven session as the screen would send it: next, decide, submit, repeat."""
    n = 0
    while True:
        item = client.get("/api/annotate/next", params={"study_id": study_id}, headers=headers).json()
        if item.get("done"):
            return n
        g = gold_of(item["item_id"])
        proposed = (item.get("proposal") or {}).get("label")
        action = "accepted" if proposed == g else "edited"
        body = {"study_id": study_id, "item_id": item["item_id"], "action": action,
                "final_label": None if action == "accepted" else g, "event_times_ms": [0, 2500, 4100]}
        r = client.post("/api/annotate/submit", json=body, headers=headers)
        assert r.status_code == 200, r.text
        n += 1


def test_simulated_session_over_http_logs_everything_and_exports_the_study_table(env, tmp_path):
    ctx, spec, study, gold, client, login, _ = env
    gold_of = lambda iid: gold[ctx.store.get("annotation_item", iid)["record_id"]]  # noqa: E731
    total = 0
    for p in study["annotators"]:
        total += drive(client, login(p), study["study_id"], gold_of, spec.label_space)
    assert total == sum(len(v) for v in study["assignment"].values())
    reviews = ctx.log.records(kind="annotation.review")
    assert len(reviews) == total and all(r["payload"]["item_id"] for r in reviews)
    assert ctx.log.verify()["ok"]
    boss = login("boss")
    dash = client.get("/api/annotate/dashboard", params={"study_id": study["study_id"]}, headers=boss).json()
    assert dash["done"] == total and dash["backlog"] == 0 and set(dash["per_condition"]) == {"A", "B", "C"}
    assert dash["agreement"]["double_annotated"] == study["double_items"]
    path = Path(client.get("/api/annotate/export", params={"study_id": study["study_id"]}, headers=boss).json()["file"])
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    assert tuple(rows[0].keys()) == EXPORT_COLUMNS and len(rows) == total
    assert all(r["annotator"].startswith("ann") for r in rows)


def test_payloads_never_reveal_gold_reason_or_a_proposal_in_condition_a(env):
    ctx, spec, study, gold, client, login, q = env
    private = ctx.store.get("review_queue_private", q["queue_id"])["reasons"]
    seen = {"A": 0, "B": 0, "C": 0}
    for p in study["annotators"]:
        h = login(p)
        cond = {a["item_id"]: a["condition"] for a in study["assignment"][p]}
        while True:
            item = client.get("/api/annotate/next", params={"study_id": study["study_id"]}, headers=h).json()
            if item.get("done"):
                break
            text = json.dumps(item).lower()
            for banned in ("gold", "hidden", "uncertainty", "diversity", "disagreement", "route", "status", "condition"):
                assert banned not in text, banned
            c = cond[item["item_id"]]
            seen[c] += 1
            if c == "A":
                assert "proposal" not in item and "judge" not in item
            if c == "B":
                assert "proposal" in item and "judge" not in item
            if private[item["item_id"]] == "gold":
                assert set(item) >= {"item_id", "evidence", "media", "position", "total"}
            client.post("/api/annotate/submit", headers=h, json={"study_id": study["study_id"], "item_id": item["item_id"],
                                                                 "action": "accepted", "event_times_ms": [0, 1000]})
    assert all(seen.values())


def test_idle_time_is_excluded():
    assert active_seconds([0, 4000, 9000]) == (9.0, 0.0)
    # A 90 second pause with no input is idle and not counted.
    assert active_seconds([0, 3000, 93000, 95000]) == (5.0, 90.0)
    assert active_seconds([0, 60000]) == (60.0, 0.0)
    assert active_seconds([0, 60001]) == (0.0, 60.001)


def test_randomisation_is_seeded_and_no_one_sees_an_item_twice(env):
    ctx, _, study, _, _, _, q = env
    again = create_study(ctx, q["queue_id"], ["ann01", "ann02", "ann03"], seed=11, double_fraction=0.3, name="again")
    assert again["assignment"] == study["assignment"]
    other = create_study(ctx, q["queue_id"], ["ann01", "ann02", "ann03"], seed=12, double_fraction=0.3, name="other")
    assert other["assignment"] != study["assignment"]
    conds: dict[tuple, set] = defaultdict(set)
    for p, slots in study["assignment"].items():
        assert len({a["item_id"] for a in slots}) == len(slots)
        assert {a["condition"] for a in slots} == {"A", "B", "C"}
        for a in slots:
            conds[(p, a["item_id"])].add(a["condition"])
    assert all(len(c) == 1 for c in conds.values())
    assert study["latin_square"] == [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]]


def test_roles_undo_adjudication_and_blurred_media(env):
    ctx, spec, study, gold, client, login, _ = env
    sid = study["study_id"]
    assert client.get("/api/annotate/next", params={"study_id": sid}).status_code == 401
    ann = login("ann01")
    assert client.get("/api/annotate/dashboard", params={"study_id": sid}, headers=ann).status_code == 403
    item = client.get("/api/annotate/next", params={"study_id": sid}, headers=ann).json()
    body = {"study_id": sid, "item_id": item["item_id"], "action": "edited", "final_label": "coat", "event_times_ms": [0, 1]}
    assert client.post("/api/annotate/submit", json=body, headers=ann).status_code == 200
    assert client.post("/api/annotate/submit", json=body, headers=ann).status_code == 400  # already decided
    assert client.post("/api/annotate/undo", json={"study_id": sid}, headers=ann).json()["item_id"] == item["item_id"]
    assert client.get("/api/annotate/next", params={"study_id": sid}, headers=ann).json()["item_id"] == item["item_id"]
    assert ctx.log.records(kind="annotation.undo")
    # Media: shown as stored by default, blurred when the site turns annotation.blur_faces on;
    # reveal is refused for a task that does not allow it.
    img = client.get(item["media"][0]["url"], headers=ann)
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    plain = cv2.imdecode(np.frombuffer(img.content, np.uint8), cv2.IMREAD_COLOR)
    assert abs(float(plain[:25].mean()) - 250) < 20, "faces are not blurred unless the site asks for it"
    ctx.settings.annotation.blur_faces = True
    img = client.get(item["media"][0]["url"], headers=ann)
    shown = cv2.imdecode(np.frombuffer(img.content, np.uint8), cv2.IMREAD_COLOR)
    assert shown[:25].std() < 40 or abs(float(shown[:25].mean()) - 250) > 20
    assert client.get(item["media"][0]["url"], params={"reveal": True, "reason": "check"}, headers=ann).status_code == 403
    # Two annotators disagree on a doubly annotated item; the adjudicator settles it.
    doubled = [iid for iid in {a["item_id"] for a in study["assignment"]["ann01"]}
               & {a["item_id"] for a in study["assignment"]["ann02"]}]
    if doubled:
        iid = doubled[0]
        for p, lab in (("ann01", "coat"), ("ann02", "jacket")):
            client.post("/api/annotate/submit", headers=login(p), json={"study_id": sid, "item_id": iid, "action": "edited",
                                                                       "final_label": lab, "event_times_ms": [0, 1000]})
        adj = login("adj01")
        open_items = client.get("/api/annotate/disagreements", params={"study_id": sid}, headers=adj).json()
        assert iid in {d["item_id"] for d in open_items}
        assert client.post("/api/annotate/adjudicate", headers=adj,
                           json={"study_id": sid, "item_id": iid, "final_label": "coat"}).status_code == 200
        assert iid not in {d["item_id"] for d in client.get("/api/annotate/disagreements", params={"study_id": sid}, headers=adj).json()}


def test_blur_hides_the_head_region():
    crop = np.full((120, 48, 3), 90, np.uint8)
    crop[5:25, 14:34] = 0
    crop[10:14, 18:22] = 255  # sharp detail where a face would be
    out = blur_heads(crop)
    assert out[10:14, 18:22].mean() < 200, "fine detail in the head region must not survive"
    assert np.array_equal(out[60:], crop[60:]), "the body stays untouched"


def test_a_pair_item_exposes_each_tracklets_crop_strip_in_order(tmp_path):
    from parallax.api.annotation_routes import media_entries

    ctx = make_ctx(tmp_path)
    for tid, n in (("c1:1:0", 3), ("c2:4:0", 2)):
        refs = [f"thumbs/{tid.replace(':', '_')}_f{i}.jpg" for i in range(n)]
        ctx.store.put("tracklet", tid, {"tracklet_id": tid, "thumb_ref": refs[0], "crop_refs": refs})
    ctx.store.put("tracklet", "c3:9:0", {"tracklet_id": "c3:9:0", "thumb_ref": "thumbs/c3.jpg"})
    ctx.store.put("annotation_item", "i1", {"item_id": "i1", "unit": {"refs": [{"tracklet_id": "c1:1:0"}, {"tracklet_id": "c2:4:0"}, {"tracklet_id": "c3:9:0"}]}})
    got = media_entries(ctx, "i1")
    assert [k for k, _ in got] == [0, 0, 0, 1, 1, 2], "frames are grouped by tracklet, a track without a strip falls back to its thumbnail"
    assert got[-1][1] == "thumbs/c3.jpg"


def test_a_not_sure_item_reaches_the_adjudicator_even_with_one_annotator(env):
    ctx, spec, study, gold, client, login, _ = env
    sid = study["study_id"]
    ann = login("ann01")
    item = client.get("/api/annotate/next", params={"study_id": sid}, headers=ann).json()
    body = {"study_id": sid, "item_id": item["item_id"], "action": "unsure", "final_label": None, "event_times_ms": [0, 500]}
    assert client.post("/api/annotate/submit", json=body, headers=ann).status_code == 200
    adj = login("adj01")
    open_items = client.get("/api/annotate/disagreements", params={"study_id": sid}, headers=adj).json()
    mine = [d for d in open_items if d["item_id"] == item["item_id"]]
    assert mine and mine[0]["reason"] == "unsure" and mine[0]["labels"][0] == "unsure"
    assert client.post("/api/annotate/adjudicate", headers=adj, json={"study_id": sid, "item_id": item["item_id"], "final_label": spec.label_space[0]}).status_code == 200
    assert item["item_id"] not in {d["item_id"] for d in client.get("/api/annotate/disagreements", params={"study_id": sid}, headers=adj).json()}


def test_an_admin_can_create_a_study_from_the_api_and_others_cannot(env):
    ctx, spec, study, gold, client, login, _ = env
    boss, ann = login("boss"), login("ann01")
    body = {"tasks": [spec.name], "annotators": ["ann01", "ann02"], "size": 10, "double_fraction": 0.5, "name": "web"}
    assert client.post("/api/annotate/study", json=body, headers=ann).status_code == 403
    opts = client.get("/api/annotate/study-options", headers=boss).json()
    assert "ann01" in opts["annotators"] and all("name" in t for t in opts["tasks"])
    bad = client.post("/api/annotate/study", json={**body, "annotators": ["adj01"]}, headers=boss)
    assert bad.status_code == 400
    ok = client.post("/api/annotate/study", json=body, headers=boss)
    assert ok.status_code == 200 and ok.json()["study_id"].startswith("s-")
    assert ctx.log.records(kind="annotation.study_created")


def test_an_event_clip_item_gets_a_playable_clip_for_its_own_time_window(tmp_path):
    import cv2

    from parallax.core.config import Camera

    ctx = make_ctx(tmp_path)
    src = tmp_path / "cr01.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for _ in range(300):
        w.write(np.zeros((120, 160, 3), np.uint8))
    w.release()
    ctx.settings.cameras = [Camera(camera_id="cr01", name="Room", source=str(src), start_time="2026-09-17T09:00:00")]
    ctx.store.put("event_record", "r1", {"record_id": "r1", "scene": {"camera_id": "cr01", "hour": 9}, "tracks": []})
    ctx.store.put("annotation_item", "i1", {"item_id": "i1", "task": "t", "record_id": "r1",
                                            "unit": {"kind": "clip", "refs": [{"clip_id": "c1", "video_id": "cr01", "start_s": 5.0, "end_s": 15.0}]}})
    create_user(ctx, "ann01", PASSWORD, ["annotator"])
    app = FastAPI()
    app.include_router(account_router(ctx))
    app.include_router(annotation_router(ctx, specs={}))
    client = TestClient(app)
    tok = client.post("/api/auth/login", json={"pseudonym": "ann01", "password": PASSWORD}).json()["token"]
    r = client.get("/api/annotate/clip/i1/0", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200 and r.headers["content-type"] == "video/webm" and len(r.content) > 1000
    assert client.get("/api/annotate/clip/i1/3", headers={"Authorization": f"Bearer {tok}"}).status_code == 404
