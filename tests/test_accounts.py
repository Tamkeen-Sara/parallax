"""Accounts: sign up and approval, password reset, lockout, Google sign in, and roles on the API."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from parallax.api import auth as A
from parallax.api.app import create_app
from tests.test_annotation_engine import make_ctx

PW = "a long passphrase 1"


@pytest.fixture()
def ctx(tmp_path):
    c = make_ctx(tmp_path)
    A.create_user(c, "admin01", PW, ["admin"])
    return c


def test_sign_up_waits_for_approval(ctx):
    A.sign_up(ctx, "ann07", "Ann07@Lab.Example", PW, "annotator")
    with pytest.raises(A.AuthError, match="waiting for an administrator"):
        A.sign_in(ctx, "ann07", PW)
    with pytest.raises(A.AuthError, match="appointed"):
        A.sign_up(ctx, "boss2", "b@lab.example", PW, "admin")
    with pytest.raises(A.AuthError, match="already registered"):
        A.sign_up(ctx, "ann08", "ann07@lab.example", PW, "operator")
    A.approve(ctx, "admin01", "ann07", ["annotator"])
    s = A.sign_in(ctx, "ann07@lab.example", PW)  # email works as the identifier too
    assert s["roles"] == ["annotator"] and A.session_for(ctx, s["token"])["pseudonym"] == "ann07"
    A.set_status(ctx, "admin01", "ann07", "disabled")
    assert A.session_for(ctx, s["token"]) is None, "disabling an account ends its sessions"
    with pytest.raises(A.AuthError, match="lowercase"):
        A.sign_up(ctx, "Ali Khan", "x@lab.example", PW, "operator")


def test_forgot_password_never_reveals_accounts_and_reset_works_once(ctx):
    A.create_user(ctx, "op01", PW, ["operator"], email="op01@lab.example")
    a = A.request_reset(ctx, "op01@lab.example")
    b = A.request_reset(ctx, "nobody@lab.example")
    assert a == b
    assert [r["pseudonym"] for r in ctx.store.query("reset_request", status="open")] == ["op01"]
    link = A.issue_reset(ctx, "op01", "admin01")
    token = link.split("token=")[1]
    A.reset_password(ctx, token, "a brand new passphrase")
    with pytest.raises(A.AuthError, match="invalid or has expired"):
        A.reset_password(ctx, token, "another new passphrase")
    assert A.sign_in(ctx, "op01", "a brand new passphrase")["pseudonym"] == "op01"
    with pytest.raises(A.AuthError):
        A.sign_in(ctx, "op01", PW)


def test_lockout_after_ten_failures(ctx):
    for _ in range(10):
        with pytest.raises(A.AuthError, match="wrong password"):
            A.sign_in(ctx, "admin01", "wrong guess here")
    with pytest.raises(A.AuthError, match="Too many failed attempts"):
        A.sign_in(ctx, "admin01", PW)


def test_google_sign_in_checks_domain_and_needs_approval(ctx):
    with pytest.raises(A.AuthError, match="not enabled"):
        A.google_sign_in(ctx, "tok", verifier=lambda t, a: {})
    ctx.settings.auth.google_client_id = "client-123"
    ctx.settings.auth.allowed_email_domains = ["seecs.edu.pk"]
    good = lambda t, aud: {"sub": "g-1", "email": "sara@seecs.edu.pk", "email_verified": True, "aud": aud}  # noqa: E731
    with pytest.raises(A.AuthError, match="Only email addresses"):
        A.google_sign_in(ctx, "tok", verifier=lambda t, a: {"sub": "g-2", "email": "x@gmail.com", "email_verified": True})
    with pytest.raises(A.AuthError, match="registered and waiting"):
        A.google_sign_in(ctx, "tok", verifier=good)
    pending = [u for u in ctx.store.query("user") if u.get("google_sub") == "g-1"][0]
    assert pending["status"] == "pending" and pending["pseudonym"].startswith("g.")
    A.approve(ctx, "admin01", pending["pseudonym"], ["operator"])
    assert A.google_sign_in(ctx, "tok", verifier=good)["roles"] == ["operator"]


def _runtime():
    return SimpleNamespace(cameras={"cam01": object()}, latest_jpeg={}, frame_cond=threading.Condition(), finished=True,
                           running=False, stop_flag=threading.Event())


def test_roles_are_enforced_across_the_api(ctx):
    ctx.settings.auth.required = True
    A.create_user(ctx, "op01", PW, ["operator"])
    A.create_user(ctx, "ann01", PW, ["annotator"])
    client = TestClient(create_app(ctx, runtime=_runtime(), start_live=False))
    assert client.get("/api/auth/config").status_code == 200
    assert client.get("/api/events").status_code == 401
    login = lambda p: client.post("/api/auth/login", json={"pseudonym": p, "password": PW})  # noqa: E731
    r = login("ann01")
    assert r.status_code == 200 and any(name.startswith("parallax_session_") for name in r.cookies.keys())
    assert client.get("/api/events").status_code == 403, "annotators do not see the operator console"
    assert client.get("/api/annotate/studies").status_code == 200
    login("op01")
    assert client.get("/api/events").status_code == 200, "the session cookie alone signs the request in"
    assert client.get("/api/users").status_code == 403
    assert client.get("/api/training/results").status_code == 403
    login("admin01")
    assert client.get("/api/users").status_code == 200
    client.post("/api/auth/logout")
    assert client.get("/api/events").status_code == 401


def test_accounts_survive_a_store_reset(tmp_path):
    from parallax.core.context import Context
    from parallax.demo.run import reset_store

    c = make_ctx(tmp_path)
    A.create_user(c, "admin01", PW, ["admin"])
    c.store.put("tracklet", "cam01:1:0", {"tracklet_id": "cam01:1:0"})
    settings = c.settings
    c.store.engine.dispose()
    reset_store(settings)
    c2 = Context.from_settings(settings)
    assert c2.store.get("tracklet", "cam01:1:0") is None
    assert A.sign_in(c2, "admin01", PW)["roles"] == ["admin"]


def test_route_roles_keep_each_role_to_its_own_screens():
    from parallax.api.auth import allowed_roles

    assert allowed_roles("/api/annotate/next", "GET") == ("annotator", "adjudicator")
    assert "operator" not in allowed_roles("/api/annotate/submit", "POST")
    for admin_only in ("/api/registry", "/api/eval/runs", "/api/eval/suites", "/api/training/results", "/api/users"):
        assert allowed_roles(admin_only, "GET") == (), admin_only
    assert allowed_roles("/api/events", "GET") == ("operator",)
    assert allowed_roles("/api/health", "GET") is None


def test_pipeline_tools_are_admin_only():
    from parallax.api.auth import allowed_roles

    for path in ("/api/pipeline/overview", "/api/pipeline/auto", "/api/pipeline/cvat/push", "/api/pipeline/companions"):
        assert allowed_roles(path, "GET") == () == allowed_roles(path, "POST"), path
