"""The admin Pipeline tools endpoints: roles, job tracking, and the companion switch."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from parallax.api.account_routes import account_router
from parallax.api.auth import create_user
from parallax.api.pipeline_routes import pipeline_router
from tests.test_annotation_engine import make_ctx

PASSWORD = "correct horse battery"


@pytest.fixture()
def env(tmp_path):
    ctx = make_ctx(tmp_path)
    for p, roles in (("boss", ["admin"]), ("ann01", ["annotator"]), ("op01", ["operator"])):
        create_user(ctx, p, PASSWORD, roles)
    ctx.store.put("companion_edge", "P1|P2", {"a": "P1", "b": "P2", "seconds_by_day": {"2026-06-01": 30.0, "2026-06-02": 12.0}, "last_ts_by_day": {}})
    app = FastAPI()
    app.include_router(account_router(ctx))
    app.include_router(pipeline_router(ctx))
    client = TestClient(app)

    def login(p: str) -> dict:
        tok = client.post("/api/auth/login", json={"pseudonym": p, "password": PASSWORD}).json()["token"]
        return {"Authorization": f"Bearer {tok}"}

    return ctx, client, login


def _wait_for_job(client, job_id: str, headers: dict, timeout: float = 10.0) -> dict:
    """Poll a job until it leaves ``running``, with a generous deadline rather than a fixed
    iteration count: the job itself (a background thread) can be slow to get scheduled under load,
    and a fixed small timeout is exactly the kind of flaky test this project's own test plan warns
    against (docs/TEST_PLAN.md)."""
    deadline = time.monotonic() + timeout
    state = client.get(f"/api/pipeline/jobs/{job_id}", headers=headers).json()
    while state["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
        state = client.get(f"/api/pipeline/jobs/{job_id}", headers=headers).json()
    return state


def test_only_admins_reach_the_pipeline_tools(env):
    ctx, client, login = env
    for who in ("ann01", "op01"):
        assert client.get("/api/pipeline/overview", headers=login(who)).status_code == 403
        assert client.post("/api/pipeline/auto", json={}, headers=login(who)).status_code == 403
    client.cookies.clear()  # the login calls above left a session cookie
    assert client.get("/api/pipeline/overview").status_code == 401
    ov = client.get("/api/pipeline/overview", headers=login("boss")).json()
    assert "sites" in ov and ov["companion"]["edges"] == 1 and ov["cvat"]["configured"] in (True, False)


def test_an_auto_run_is_tracked_as_a_job_and_logged(env, monkeypatch, tmp_path):
    ctx, client, login = env
    import parallax.pipelines.annotation.auto as auto

    def fake_run(opts):
        (opts.out).mkdir(parents=True, exist_ok=True)
        (opts.out / "manifest.json").write_text("{}")
        return {"counts": {"identity": 3}, "skipped": [{"item": "judge", "reason": "no model"}], "stages": [{"stand_ins": ["gait encoder"]}]}

    monkeypatch.setattr(auto, "run_auto", fake_run)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs" / "sites").mkdir(parents=True)
    (tmp_path / "configs" / "sites" / "demo.yaml").write_text("site: demo\n")
    boss = login("boss")
    assert client.post("/api/pipeline/auto", json={"site": "../../etc/passwd"}, headers=boss).status_code == 400
    job = client.post("/api/pipeline/auto", json={"site": "configs/sites/demo.yaml", "end_s": "30"}, headers=boss).json()
    state = _wait_for_job(client, job["job_id"], boss)
    assert state["status"] == "done" and state["result"]["counts"] == {"identity": 3}
    kinds = [r["kind"] for r in ctx.log.records()]
    assert "pipeline.job_started" in kinds and "pipeline.job_finished" in kinds


def test_a_second_auto_job_of_the_same_kind_is_refused_while_one_runs(env, monkeypatch, tmp_path):
    ctx, client, login = env
    import parallax.pipelines.annotation.auto as auto

    started = threading.Event()
    release = threading.Event()

    def blocking_run(opts):
        started.set()
        release.wait(timeout=5)
        return {"counts": {}, "skipped": [], "stages": []}

    monkeypatch.setattr(auto, "run_auto", blocking_run)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs" / "sites").mkdir(parents=True)
    (tmp_path / "configs" / "sites" / "demo.yaml").write_text("site: demo\n")
    boss = login("boss")
    try:
        first = client.post("/api/pipeline/auto", json={"site": "configs/sites/demo.yaml"}, headers=boss)
        assert first.status_code == 200
        assert started.wait(timeout=5), "the job thread never started"
        second = client.post("/api/pipeline/auto", json={"site": "configs/sites/demo.yaml"}, headers=boss)
        assert second.status_code == 409
        assert first.json()["job_id"] in second.json()["detail"]
    finally:
        release.set()


def test_a_job_whose_function_raises_is_recorded_as_failed(env, monkeypatch, tmp_path):
    ctx, client, login = env
    import parallax.pipelines.annotation.auto as auto

    def broken_run(opts):
        raise RuntimeError("no GPU reachable")

    monkeypatch.setattr(auto, "run_auto", broken_run)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs" / "sites").mkdir(parents=True)
    (tmp_path / "configs" / "sites" / "demo.yaml").write_text("site: demo\n")
    boss = login("boss")
    job = client.post("/api/pipeline/auto", json={"site": "configs/sites/demo.yaml"}, headers=boss).json()
    state = _wait_for_job(client, job["job_id"], boss)
    assert state["status"] == "failed"
    assert "no GPU reachable" in state["error"]


def test_an_unknown_job_id_is_404(env):
    _, client, login = env
    assert client.get("/api/pipeline/jobs/no-such-job", headers=login("boss")).status_code == 404


def test_auto_rejects_a_non_numeric_option(env, monkeypatch, tmp_path):
    _, client, login = env
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs" / "sites").mkdir(parents=True)
    (tmp_path / "configs" / "sites" / "demo.yaml").write_text("site: demo\n")
    res = client.post("/api/pipeline/auto", json={"site": "configs/sites/demo.yaml", "end_s": "not-a-number"}, headers=login("boss"))
    assert res.status_code == 400 and "end_s" in res.json()["detail"]


def test_cvat_state_reports_not_configured_without_credentials(env, monkeypatch):
    _, client, login = env
    monkeypatch.delenv("CVAT_USERNAME", raising=False)
    monkeypatch.delenv("CVAT_PASSWORD", raising=False)
    ov = client.get("/api/pipeline/overview", headers=login("boss")).json()
    assert ov["cvat"] == {"base_url": ov["cvat"]["base_url"], "configured": False, "reachable": False, "note": ov["cvat"]["note"]}
    assert "CVAT_USERNAME" in ov["cvat"]["note"]


def test_cvat_state_reports_reachable_and_unreachable(env, monkeypatch):
    _, client, login = env
    monkeypatch.setenv("CVAT_USERNAME", "root")
    monkeypatch.setenv("CVAT_PASSWORD", "secret")

    class Resp:
        status_code = 200

    import httpx

    monkeypatch.setattr(httpx, "get", lambda *a, **k: Resp())
    up = client.get("/api/pipeline/overview", headers=login("boss")).json()
    assert up["cvat"]["configured"] is True and up["cvat"]["reachable"] is True

    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", boom)
    down = client.get("/api/pipeline/overview", headers=login("boss")).json()
    assert down["cvat"]["configured"] is True and down["cvat"]["reachable"] is False
    assert "not answering" in down["cvat"]["note"]


def test_cvat_push_validates_its_input_before_a_job_ever_starts(env, tmp_path):
    _, client, login = env
    boss = login("boss")
    missing = client.post("/api/pipeline/cvat/push", json={"video": str(tmp_path / "no-such-file.mp4"), "clip_id": "c1"}, headers=boss)
    assert missing.status_code == 400 and "existing video file" in missing.json()["detail"]

    video = tmp_path / "a.mp4"
    video.write_bytes(b"not a real video")
    bad_annotator = client.post("/api/pipeline/cvat/push", json={"video": str(video), "clip_id": "c1", "annotator": "made-up"}, headers=boss)
    assert bad_annotator.status_code == 400 and "motion, perception or grounded_sam2" in bad_annotator.json()["detail"]
    assert client.get("/api/pipeline/jobs", headers=boss).json() == [], "no job was ever started from a refused request"


def test_cvat_state_reports_a_server_error_as_unreachable(env, monkeypatch):
    _, client, login = env
    monkeypatch.setenv("CVAT_USERNAME", "root")
    monkeypatch.setenv("CVAT_PASSWORD", "secret")

    class Resp:
        status_code = 503

    import httpx

    monkeypatch.setattr(httpx, "get", lambda *a, **k: Resp())
    ov = client.get("/api/pipeline/overview", headers=login("boss")).json()
    assert ov["cvat"]["configured"] is True and ov["cvat"]["reachable"] is False
    assert "status 503" in ov["cvat"]["note"]


def test_cvat_pull_requires_a_clip_id(env):
    _, client, login = env
    res = client.post("/api/pipeline/cvat/pull", json={}, headers=login("boss"))
    assert res.status_code == 400 and "which clip" in res.json()["detail"]


def test_cvat_pull_reports_a_cvat_error_as_a_bad_gateway(env, monkeypatch):
    _, client, login = env
    from parallax.pipelines.annotation import cvat as cv

    def boom(client, clip_id, store, log, reviewer=""):
        raise RuntimeError("CVAT task 9 has no annotations yet")

    monkeypatch.setattr(cv, "import_corrected", boom)
    monkeypatch.setenv("CVAT_USERNAME", "root")
    monkeypatch.setenv("CVAT_PASSWORD", "secret")
    res = client.post("/api/pipeline/cvat/pull", json={"clip_id": "c1"}, headers=login("boss"))
    assert res.status_code == 502 and "no annotations yet" in res.json()["detail"]


def test_cvat_clips_lists_tracks_by_origin(env):
    ctx, client, login = env
    from parallax.pipelines.annotation.cvat import TRACK_KIND

    ctx.store.put(TRACK_KIND, "c1:1", {"clip_id": "c1", "origin": "auto"})
    ctx.store.put(TRACK_KIND, "c1:2", {"clip_id": "c1", "origin": "corrected"})
    ctx.store.put(TRACK_KIND, "c2:1", {"clip_id": "c2", "origin": "new"})
    rows = client.get("/api/pipeline/cvat/clips", headers=login("boss")).json()
    assert rows == [
        {"clip_id": "c1", "tracks": 2, "auto": 1, "corrected": 1, "new": 0},
        {"clip_id": "c2", "tracks": 1, "auto": 0, "corrected": 0, "new": 1},
    ]


def test_companion_edges_are_listed_and_the_switch_is_logged(env):
    ctx, client, login = env
    boss = login("boss")
    data = client.get("/api/pipeline/companions", headers=boss).json()
    assert data["rows"][0]["a"] == "P1" and data["rows"][0]["days"] == 2 and data["rows"][0]["counts"] is True
    assert "relationship" in data["note"]
    state = client.post("/api/pipeline/companions/enable", json={"enabled": True}, headers=boss).json()
    assert state["enabled"] is True and ctx.settings.reid.companion_prior is True
    assert ctx.log.records(kind="pipeline.companion_prior_switched")
