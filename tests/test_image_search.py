"""Module 3 search by example photo (plan Task 2.7): masking, guardrails, audit log, roles, agent tool."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from parallax.api import auth as A
from parallax.api.app import create_app
from parallax.modules.reid.embedders import HistogramEmbedder
from parallax.modules.search.image_query import ImageSearchError, RateLimiter, mask_query_crop
from parallax.modules.search.module import SearchModule
from tests.test_annotation_engine import make_ctx

PW = "a long passphrase 1"
REASON = "Lost property: bag left near the library"
T0 = 1_700_000_000.0


def person(shirt, trousers=(60, 60, 60), h=160, w=64) -> np.ndarray:
    """A tall crop: a noisy bright skin patch at the top as the face, then a shirt and trousers."""
    rng = np.random.default_rng(3)
    img = np.zeros((h, w, 3), np.uint8)
    img[: int(h * 0.2)] = rng.integers(0, 255, (int(h * 0.2), w, 3), dtype=np.uint8)
    img[int(h * 0.2): int(h * 0.55)] = shirt
    img[int(h * 0.55):] = trousers
    return img


class Spy(HistogramEmbedder):
    """The real colour embedder that remembers every crop it was asked to embed."""

    def __init__(self):
        super().__init__()
        self.seen: list[np.ndarray] = []

    def embed(self, crops):
        self.seen += [c.copy() for c in crops]
        return super().embed(crops)


class FakeReid:
    def __init__(self, embedder):
        self.embedder = embedder


COLOURS = {"red": (30, 30, 200), "green": (40, 170, 40), "blue": (200, 60, 30)}


@pytest.fixture()
def env(tmp_path):
    ctx = make_ctx(tmp_path)
    ctx.settings.search.image_queries_per_hour = 4
    spy = Spy()
    mod = SearchModule()
    mod.load(ctx)
    mod.bind_appearance(FakeReid(spy))
    # Nine tracklets: three colours, each seen on cam01, cam02 and cam03, spread over three hours.
    n = 0
    for cam in ("cam01", "cam02", "cam03"):
        for name, bgr in COLOURS.items():
            tid = f"{cam}:{n}:0"
            crop = person(bgr)
            ref = f"thumbs/{cam}_{n}.jpg"
            ctx.store.save_image(ref, crop, quality=100)
            ts = T0 + n * 1200.0
            ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": cam, "start_ts": ts, "end_ts": ts + 5, "thumb_ref": ref,
                                            "crop_refs": [ref], "global_id": f"P{n % 3}", "verdict": "known"},
                          camera_id=cam, ts=ts, global_id=f"P{n % 3}", status="known")
            ctx.store.add_vector("reid_tracklet", tid, HistogramEmbedder().embed([crop])[0], owner=f"P{n % 3}", camera_id=cam, ts=ts)
            n += 1
    spy.seen.clear()
    rt = type("RT", (), {})()
    rt.search, rt.running, rt.finished = mod, False, True
    rt.stop = lambda: None
    return ctx, mod, spy, create_app(ctx, runtime=rt, start_live=False)


def jpeg(img) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


def form(**over):
    base = {"reason": REASON, "ts_from": str(T0 - 10), "ts_to": str(T0 + 4 * 3600)}
    base.update({k: str(v) for k, v in over.items() if v is not None})
    return {k: v for k, v in base.items() if k not in over or over[k] is not None}


def post(app, data, image=None, headers=None):
    files = {"photo": ("q.jpg", image if image is not None else jpeg(person(COLOURS["red"])), "image/jpeg")}
    return TestClient(app).post("/api/search/image", data=data, files=files, headers=headers or {})


def test_missing_reason_is_rejected_and_nothing_is_logged(env):
    ctx, _, _, app = env
    r = post(app, form(reason=None))
    assert r.status_code == 422 and "reason" in r.json()["detail"]
    assert post(app, form(reason="too short")).status_code == 422
    assert not [x for x in ctx.log.records() if x["kind"] == "search_by_image"]


def test_missing_or_bad_window_is_rejected(env):
    _, _, _, app = env
    assert post(app, form(ts_from=None)).status_code == 422
    assert post(app, form(ts_to=None)).status_code == 422
    assert post(app, form(ts_from=T0 + 100, ts_to=T0)).status_code == 422
    assert post(app, form(ts_from=T0, ts_to=T0 + 30 * 24 * 3600)).status_code == 422, "a window longer than the configured maximum"


def test_face_region_is_masked_in_the_embedded_crop(env):
    _, _, spy, app = env
    original = person(COLOURS["red"])
    assert post(app, form(), image=jpeg(original)).status_code == 200
    assert len(spy.seen) == 1
    sent = spy.seen[0]
    head = slice(0, 28)  # inside the noisy face rows, clear of the shirt below it
    # The synthetic face is random noise. After masking the embedded head has almost no detail left.
    assert sent[head].astype(float).std() < 0.25 * original[head].astype(float).std()
    # Below the head the crop reaches the model unchanged apart from JPEG coding of the upload.
    body = slice(int(160 * 0.3), 160)
    assert np.abs(sent[body].astype(int) - original[body].astype(int)).mean() < 6


def test_square_photo_masks_a_larger_share(env):
    img = np.random.default_rng(1).integers(0, 255, (100, 100, 3), dtype=np.uint8)
    out = mask_query_crop(img)
    assert out[:45].std() < 0.25 * img[:45].std()
    assert np.array_equal(out[60:], img[60:])


def test_pose_keypoints_decide_the_masked_region():
    img = np.random.default_rng(2).integers(0, 255, (200, 80, 3), dtype=np.uint8)
    kps = [[40, 20, 0.9], [34, 16, 0.9], [46, 16, 0.9], [28, 20, 0.9], [52, 20, 0.9]]
    out = mask_query_crop(img, kps)
    assert out[2:30, 20:60].std() < 0.25 * img[2:30, 20:60].std()
    assert np.array_equal(out[120:], img[120:])


def test_results_are_ordered_by_score_and_stay_in_the_window(env):
    _, _, _, app = env
    r = post(app, form(ts_from=T0 + 1200 * 2 - 1, ts_to=T0 + 1200 * 6 + 1))
    assert r.status_code == 200
    body = r.json()
    # Five tracklets fall in this window but they are only three people (P0, P1, P2 cycle through
    # every camera); one row per person, not one row per tracklet.
    scores = [x["score"] for x in body["results"]]
    assert scores == sorted(scores, reverse=True) and len(scores) == 3
    assert {x["module2_id"] for x in body["results"]} == {"P0", "P1", "P2"}
    assert sum(len(x["other_sightings"]) for x in body["results"]) == 2
    assert all(T0 + 1200 * 2 - 1 <= x["ts"] <= T0 + 1200 * 6 + 1 for x in body["results"])
    assert body["searched_tracklets"] == 5 and body["faces_masked"] and body["logged"]
    # A red query ranks the red tracklets first.
    top = body["results"][0]
    assert top["score"] > body["results"][-1]["score"]
    for x in body["results"]:
        assert set(x) >= {"tracklet_id", "score", "camera_id", "ts", "thumb_ref", "clip_url", "module2_verdict", "module2_id"}
        assert "name" not in x


def test_the_same_person_fills_only_one_row_even_with_many_sightings(env):
    """A person seen on every camera in the window must not push other people out of the results."""
    ctx, _, _, app = env
    for i in range(5):
        tid = f"camX:{900 + i}:0"
        crop = person(COLOURS["red"])
        ref = f"thumbs/extra_{i}.jpg"
        ctx.store.save_image(ref, crop, quality=100)
        ts = T0 + 300.0 * i
        ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "camX", "start_ts": ts, "end_ts": ts + 5, "thumb_ref": ref,
                                        "crop_refs": [ref], "global_id": "P0", "verdict": "known"},
                      camera_id="camX", ts=ts, global_id="P0", status="known")
        ctx.store.add_vector("reid_tracklet", tid, HistogramEmbedder().embed([crop])[0], owner="P0", camera_id="camX", ts=ts)
    body = post(app, form(ts_from=T0 - 10, ts_to=T0 + 1200.0)).json()
    p0_rows = [x for x in body["results"] if x["module2_id"] == "P0"]
    assert len(p0_rows) == 1
    assert len(p0_rows[0]["other_sightings"]) >= 5


def test_camera_filter_restricts_results(env):
    _, _, _, app = env
    body = post(app, form(camera_ids="cam02")).json()
    assert body["results"] and {x["camera_id"] for x in body["results"]} == {"cam02"}


def test_query_is_in_the_log_without_image_bytes(env):
    ctx, _, _, app = env
    r = post(app, form(camera_ids="cam01,cam02"))
    recs = [x for x in ctx.log.records() if x["kind"] == "search_by_image"]
    assert len(recs) == 1
    p = recs[0]["payload"]
    assert recs[0]["actor"] == "operator" and p["reason"] == REASON and p["masked"] is True
    assert p["ts_from"] == pytest.approx(T0 - 10) and p["camera_ids"] == ["cam01", "cam02"]
    assert [x["tracklet_id"] for x in p["results"]] == [x["tracklet_id"] for x in r.json()["results"]]
    assert len(p["image_digest"]) == 16
    assert "photo" not in str(p) and ctx.log.verify()["ok"]


def test_rate_limit_is_enforced_per_user(env):
    ctx, _, _, app = env
    assert [post(app, form()).status_code for _ in range(4)] == [200] * 4
    r = post(app, form())
    assert r.status_code == 429
    refused = [x for x in ctx.log.records() if x["kind"] == "search_by_image_refused"]
    assert len(refused) == 1 and refused[0]["payload"]["why"] == "rate limit"


def test_rate_limiter_window_slides():
    rl = RateLimiter(window=100)
    assert rl.check("a", 2, now=0) and rl.check("a", 2, now=10)
    assert not rl.check("a", 2, now=20) and rl.check("b", 2, now=20)
    assert rl.check("a", 2, now=101), "the first call has left the window"


def test_bad_upload_is_refused(env):
    _, _, _, app = env
    assert post(app, form(), image=b"not an image").status_code == 400
    assert post(app, form()).status_code == 200


def test_roles_operator_and_admin_only(env):
    ctx, _, _, app = env
    ctx.settings.auth.required = True
    for p, roles in (("op01", ["operator"]), ("ann01", ["annotator"]), ("adj01", ["adjudicator"]), ("boss", ["admin"])):
        A.create_user(ctx, p, PW, roles)
    client = TestClient(app)

    def hdr(p):
        return {"Authorization": f"Bearer {client.post('/api/auth/login', json={'pseudonym': p, 'password': PW}).json()['token']}"}

    assert post(app, form()).status_code == 401
    assert post(app, form(), headers=hdr("ann01")).status_code == 403
    assert post(app, form(), headers=hdr("adj01")).status_code == 403
    assert post(app, form(), headers=hdr("op01")).status_code == 200
    assert post(app, form(), headers=hdr("boss")).status_code == 200
    who = [x["actor"] for x in ctx.log.records() if x["kind"] == "search_by_image"]
    assert who == ["op01", "boss"], "the log names the signed in user"
    assert A.allowed_roles("/api/search/image", "POST") == ("operator",)


def test_search_from_a_stored_tracklet_excludes_itself(env):
    _, _, spy, app = env
    r = TestClient(app).post("/api/search/image", data={**form(), "tracklet_id": "cam01:0:0"})
    assert r.status_code == 200
    ids = [x["tracklet_id"] for x in r.json()["results"]]
    assert "cam01:0:0" not in ids and len(spy.seen) == 1
    assert TestClient(app).post("/api/search/image", data={**form(), "tracklet_id": "nope"}).status_code == 404
    assert TestClient(app).post("/api/search/image", data=form()).status_code == 422, "neither a photo nor a tracklet"


def test_agent_tool_cites_system_facts_and_keeps_similarity_as_candidate(env):
    ctx, mod, _, _ = env
    names = {t.name for t in mod.tools()}
    assert "search_by_image" in names
    out = mod.tool_image_search("cam01:0:0", REASON, T0 - 10, T0 + 4 * 3600)
    claims = out["claims"]
    assert claims[0]["direct_data"] is True and claims[0]["topic"].startswith("image_search_rank:")
    assert all(c["direct_data"] is False for c in claims[1:]) and "not a confirmed match" in claims[1]["text"]
    assert all("same person" not in c["text"] for c in claims)
    rec = [x for x in ctx.log.records() if x["kind"] == "search_by_image"][-1]
    assert rec["actor"] == "agent" and rec["payload"]["source"] == "tracklet"
    # Guardrails apply to the agent too: no reason, no window.
    assert mod.tool_image_search("cam01:0:0", "", T0, T0 + 10)["result"]["status"] == "refused"
    assert mod.tool_image_search("cam01:0:0", REASON, None, None)["result"]["status"] == "refused"


def test_agent_sentences_citing_only_candidates_are_still_removed(env):
    from parallax.modules.base import ToolSpec
    from parallax.orchestrator.agent import Orchestrator
    from parallax.orchestrator.llm import LLMClient, LLMResponse, ToolCall

    ctx, mod, _, _ = env
    spec = next(t for t in mod.tools() if t.name == "search_by_image")

    class Client(LLMClient):
        name, model, n = "fixed", "fixed", 0

        def complete(self, system, user, tools, state=None):
            self.n += 1
            if self.n == 1:
                args = {"tracklet_id": "cam01:0:0", "reason": REASON, "ts_from": T0 - 10, "ts_to": T0 + 4 * 3600}
                return LLMResponse([ToolCall("search_by_image", args)], model="fixed", input_tokens=10, output_tokens=5)
            # C1 is the system fact (verified). C2 is a similarity guess (candidate only).
            concl = {"verdict": "answer", "explanation": [{"text": "Fact.", "claim_ids": ["C1"]}, {"text": "They are the same person.", "claim_ids": ["C2"]}]}
            return LLMResponse([ToolCall("conclude", concl)], model="fixed", input_tokens=10, output_tokens=5)

    orch = Orchestrator(ctx, [ToolSpec(spec.name, spec.description, spec.parameters, spec.fn, spec.module)])
    orch.clients = [Client()]
    case = orch.run(question="who looks like the person in cam01:0:0?")
    assert [s["claim_ids"] for s in case.explanation] == [["C1"]]
    assert any("unverified" in n for n in case.guardrail_notes)


def test_cached_embedder_refuses_a_photo(env):
    ctx, mod, _, _ = env
    mod.reid.embedder.can_embed_images = False
    with pytest.raises(ImageSearchError) as e:
        mod.images.search("u", [person(COLOURS["red"])], REASON, T0 - 10, T0 + 100)
    assert e.value.status == 503


class FakeCachedEmbedder:
    """Stands in for parallax.perception.cache.CachedEmbedder: it replays a cache and names the
    bundle version the cache was built with, but cannot embed a fresh photo itself."""

    can_embed_images = False
    name = "cached-replay"

    def __init__(self, appearance_version):
        self.cache = type("C", (), {"meta": {"appearance": appearance_version}})()


def test_a_cache_replay_site_still_embeds_a_query_photo_with_the_same_bundle(env, monkeypatch):
    """A site whose live pipeline replays a perception cache gives Module 2 a CachedEmbedder, which
    cannot embed an arbitrary photo; search by photo still needs to work there, using a live
    instance of the exact bundle version the cache was built with."""
    ctx, mod, _, _ = env
    monkeypatch.setattr(ctx.registry, "resolve", lambda module, component, version: "fake/bundle/dir")
    live = Spy()
    monkeypatch.setattr("parallax.modules.reid.embedders.build_embedder", lambda kind, bdir: live)
    mod.bind_appearance(FakeReid(FakeCachedEmbedder("2026.11.10-181557")))

    res = mod.images.search("u", [person(COLOURS["red"])], REASON, T0 - 10, T0 + 100)

    assert res["results"], "the live fallback embedder should let the search run and return matches"
    assert live.seen, "the query photo was embedded with the live fallback, not refused"
    # Built once and reused, not rebuilt on every query.
    second = mod.images._live_fallback(mod.reid.embedder)
    assert second is live
