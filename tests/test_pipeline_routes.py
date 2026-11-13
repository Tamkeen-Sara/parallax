"""The admin Pipeline tools endpoints: roles, job tracking, and the companion switch."""

from __future__ import annotations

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
    for _ in range(50):
        state = client.get(f"/api/pipeline/jobs/{job['job_id']}", headers=boss).json()
        if state["status"] != "running":
            break
        time.sleep(0.1)
    assert state["status"] == "done" and state["result"]["counts"] == {"identity": 3}
    kinds = [r["kind"] for r in ctx.log.records()]
    assert "pipeline.job_started" in kinds and "pipeline.job_finished" in kinds


def test_companion_edges_are_listed_and_the_switch_is_logged(env):
    ctx, client, login = env
    boss = login("boss")
    data = client.get("/api/pipeline/companions", headers=boss).json()
    assert data["rows"][0]["a"] == "P1" and data["rows"][0]["days"] == 2 and data["rows"][0]["counts"] is True
    assert "relationship" in data["note"]
    state = client.post("/api/pipeline/companions/enable", json={"enabled": True}, headers=boss).json()
    assert state["enabled"] is True and ctx.settings.reid.companion_prior is True
    assert ctx.log.records(kind="pipeline.companion_prior_switched")
