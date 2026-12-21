"""An identity id that was merged into another must resolve to where it went, not to a stub.

D-29: clicking a search result for an id that had since been merged away showed a near empty
record instead of the identity it is now part of, because the merged identity's own document only
said ``merged_into: True`` and never named where it went.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from parallax.core.config import Settings
from parallax.core.context import Context


def make_ctx(tmp_path):
    s = Settings(
        site="t",
        strict_models=False,
        data_class="public",
        store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "ev"), "eventlog_path": str(tmp_path / "log.jsonl"), "artifacts_dir": str(tmp_path / "a")},
    )
    return Context.from_settings(s)


def put_identity(ctx, gid, merged_into=None):
    doc = {"global_id": gid, "merged_into": merged_into} if merged_into else {"global_id": gid, "first_ts": 0.0, "intervals": []}
    ctx.store.put("identity", gid, doc, global_id=gid, status="merged" if merged_into else "confirmed")


def test_an_id_merged_into_another_resolves_to_the_survivor(tmp_path):
    ctx = make_ctx(tmp_path)
    put_identity(ctx, "P1")
    put_identity(ctx, "P2", merged_into="P1")
    from parallax.api.app import create_app

    app = create_app(ctx, start_live=False)
    body = TestClient(app).get("/api/identities/P2").json()
    assert body["identity"]["global_id"] == "P1"
    assert body["identity"]["merged_from"] == "P2"


def test_a_chain_of_merges_resolves_to_the_final_survivor(tmp_path):
    ctx = make_ctx(tmp_path)
    put_identity(ctx, "P1")
    put_identity(ctx, "P2", merged_into="P1")
    put_identity(ctx, "P3", merged_into="P2")
    from parallax.api.app import create_app

    app = create_app(ctx, start_live=False)
    body = TestClient(app).get("/api/identities/P3").json()
    assert body["identity"]["global_id"] == "P1"
    assert body["identity"]["merged_from"] == "P3"


def test_an_identity_that_was_never_merged_is_unchanged(tmp_path):
    ctx = make_ctx(tmp_path)
    put_identity(ctx, "P1")
    from parallax.api.app import create_app

    app = create_app(ctx, start_live=False)
    body = TestClient(app).get("/api/identities/P1").json()
    assert body["identity"]["global_id"] == "P1"
    assert "merged_from" not in body["identity"]
