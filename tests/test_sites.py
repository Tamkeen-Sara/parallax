"""F3: site id everywhere and roles per site (docs/mvp/PHASE_A_SPEC.md)."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from parallax.api import auth as A
from parallax.core.context import Context
from parallax.core.store import Store

PASSWORD = "correct horse battery"


# The store: rows belong to a site.


def test_sites_sharing_a_database_never_see_each_other(tmp_path):
    url = f"sqlite:///{tmp_path}/shared.db"
    a, b = Store(url, str(tmp_path / "ea"), site_id="site_a"), Store(url, str(tmp_path / "eb"), site_id="site_b")
    a.put("identity", "P1", {"global_id": "P1", "who": "a"}, global_id="P1")
    b.put("identity", "P1", {"global_id": "P1", "who": "b"}, global_id="P1")
    assert a.get("identity", "P1")["who"] == "a" and b.get("identity", "P1")["who"] == "b"
    assert a.get("identity", "P1")["site_id"] == "site_a"
    assert [d["who"] for d in a.query("identity")] == ["a"] and a.count("identity") == 1
    a.add_vector("reid_tracklet", "t1", np.ones(4))
    assert b.vectors("reid_tracklet") == {} and b.search("reid_tracklet", np.ones(4)) == []
    # Accounts belong to no site, so both see the same account.
    a.put("user", "ann03", {"pseudonym": "ann03"})
    assert b.get("user", "ann03")["site_id"] == "*"
    a.reset()
    assert a.count("identity") == 0 and b.count("identity") == 1 and b.get("user", "ann03") is not None


def test_every_stored_document_carries_its_site(tmp_path):
    from parallax.core.schemas import Event, Severity

    s = Store(f"sqlite:///{tmp_path}/p.db", str(tmp_path / "e"), site_id="meva_a")
    s.put("event", "ev-1", Event(event_id="ev-1", kind="fall", camera_id="c", ts_start=1.0, ts_end=2.0, frame_idx=1, score=0.5, severity=Severity.high, tier=1, source_module="anomaly"))
    s.put("activity", "c:1", {"camera_id": "c"})
    assert {d["site_id"] for kind in ("event", "activity") for d in s.query(kind)} == {"meva_a"}


@pytest.mark.sqlite_only
def test_a_database_from_before_sites_is_migrated_to_the_site_that_opens_it(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE docs (kind VARCHAR(32) NOT NULL, id VARCHAR(96) NOT NULL, camera_id VARCHAR(64), ts FLOAT, global_id VARCHAR(64),
                           status VARCHAR(32), updated_at FLOAT NOT NULL, doc TEXT NOT NULL, PRIMARY KEY (kind, id));
        CREATE INDEX ix_docs_kind_ts ON docs (kind, ts);
        CREATE TABLE vectors (collection VARCHAR(48) NOT NULL, key VARCHAR(128) NOT NULL, owner VARCHAR(96), camera_id VARCHAR(64), ts FLOAT,
                              dim FLOAT NOT NULL, vec BLOB NOT NULL, meta TEXT, PRIMARY KEY (collection, key));
        """
    )
    con.execute("INSERT INTO docs VALUES ('tracklet', 'cam1:1:0', 'cam1', 5.0, 'P1', 'known', 1.0, ?)", (json.dumps({"tracklet_id": "cam1:1:0"}),))
    con.execute("INSERT INTO docs VALUES ('user', 'ann03', NULL, 1.0, NULL, 'active', 1.0, ?)", (json.dumps({"pseudonym": "ann03", "roles": ["operator"]}),))
    con.execute("INSERT INTO vectors VALUES ('reid_tracklet', 'cam1:1:0', 'P1', 'cam1', 5.0, 4, ?, '{}')", (np.ones(4, np.float32).tobytes(),))
    con.commit()
    con.close()

    s = Store(f"sqlite:///{db}", str(tmp_path / "e"), site_id="chirla_b")
    assert s.migrated == 3
    t = s.get("tracklet", "cam1:1:0")
    assert t["site_id"] == "chirla_b" and s.query("tracklet", global_id="P1")
    assert s.get("user", "ann03")["site_id"] == "*"
    assert list(s.vectors("reid_tracklet")) == ["cam1:1:0"]
    # Opening again changes nothing, and another site in the same file starts empty.
    assert Store(f"sqlite:///{db}", str(tmp_path / "e"), site_id="chirla_b").migrated == 0
    assert Store(f"sqlite:///{db}", str(tmp_path / "e"), site_id="meva_a").count("tracklet") == 0
    # The old role list means those roles on every site.
    assert A.roles_on(s.get("user", "ann03"), "meva_a") == ["operator"]


def test_site_id_is_read_from_either_key(tmp_path):
    from parallax.core.config import load_settings

    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({"site_id": "meva_a", "cameras": [{"camera_id": "c1", "name": "c1", "source": "x.mp4", "site": "other"}]}))
    s = load_settings(p)
    assert s.site == "meva_a" and s.site_id == "meva_a" and s.cameras[0].site == "meva_a"
    p.write_text(yaml.safe_dump({"site_id": "meva_a", "site": "demo"}))
    with pytest.raises(ValueError):
        load_settings(p)


# Roles per site.


def test_roles_on_a_site():
    u = {"roles": {"meva_a": ["operator"], "chirla_b": ["viewer"], "*": ["annotator"]}}
    assert A.roles_on(u, "meva_a") == ["annotator", "operator"]
    assert A.roles_on(u, "chirla_b") == ["annotator", "viewer"]
    assert A.roles_on(u, "other") == ["annotator"]
    assert A.roles_on({"roles": {"meva_a": ["site_admin"]}}, "meva_a") == ["adjudicator", "annotator", "operator", "site_admin", "viewer"]
    assert A.roles_on({"roles": ["admin"]}, "anything") == ["admin"]


def test_what_each_role_may_do():
    op, view, sa = ["operator"], ["viewer"], ["site_admin"]
    assert A.permitted(op, ("operator",), "/api/events", "GET") and A.permitted(op, ("operator",), "/api/events/x/ack", "POST")
    assert A.permitted(view, ("operator",), "/api/events", "GET")
    assert not A.permitted(view, ("operator",), "/api/events/x/ack", "POST")
    assert not A.permitted(view, ("operator",), "/api/search/image", "GET")
    assert A.permitted(view, ("operator",), "/api/search", "POST") and not A.permitted(view, ("operator",), "/api/search/image", "POST")
    assert not A.permitted(op, (), "/api/eval/runs", "GET")
    assert A.permitted(sa, (), "/api/eval/runs", "GET") and not A.permitted(sa, (), "/api/users", "GET")
    assert A.permitted(["admin"], (), "/api/users", "GET")


def test_admin_is_only_for_every_site(tmp_path):
    ctx = _ctx_only(tmp_path)
    with pytest.raises(A.AuthError, match="site_admin"):
        A.create_user(ctx, "boss01", PASSWORD, {"meva_a": ["admin"]})
    u = A.create_user(ctx, "op001", PASSWORD, ["operator"], on="meva_a")
    assert u["roles"] == {"meva_a": ["operator"]}
    u = A.approve(ctx, "cli", "op001", ["viewer"], on="chirla_b")
    assert u["roles"] == {"chirla_b": ["viewer"], "meva_a": ["operator"]}


def _ctx_only(tmp_path):
    from parallax.core.config import Settings

    return Context.from_settings(Settings(site="meva_a", store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                                                                "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")}))


# Two sites served together.


def _site_file(root: Path, site_id: str, db: Path, timezone: str = "Asia/Karachi") -> str:
    cfg = yaml.safe_load(Path("configs/sites/demo.yaml").read_text())
    cfg.pop("site", None)
    cfg["site_id"] = site_id
    cfg["timezone"] = timezone
    cfg["store"] = {"url": f"sqlite:///{db}", "evidence_dir": str(root / site_id / "evidence"),
                    "eventlog_path": str(root / site_id / "log.jsonl"), "artifacts_dir": str(root / "artifacts")}
    cfg["reid"]["site_calibration"] = None
    cfg["agent"] = {"provider": "scripted", "fallback_provider": None}
    cfg.setdefault("auth", {})["required"] = True
    cfg["strict_models"] = False  # copies of the synthetic demo, which runs on stand-ins by design
    p = root / f"{site_id}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """Sites A and B in one server. A has its own database, B shares a second one with nobody."""
    from parallax.api.multisite import create_multisite_app
    from parallax.core.schemas import Event, Severity

    root = tmp_path_factory.mktemp("two_sites")
    vids = Path("data/demo/videos")
    if not (vids / "index.json").exists():
        from parallax.demo.synthetic import generate

        generate(vids)
    ctx_a = Context.load(_site_file(root, "meva_a", root / "a.db"))
    # B keeps a different clock, as MEVA site A (UTC-4) and a campus site (UTC+5) do in one server.
    ctx_b = Context.load(_site_file(root, "chirla_b", root / "b.db", timezone="Etc/GMT+4"))
    for ctx, who in ((ctx_a, "a"), (ctx_b, "b")):
        ctx.store.put("event", f"ev-{who}", Event(event_id=f"ev-{who}", kind="fall", camera_id="cam01", ts_start=1.0, ts_end=2.0, frame_idx=1,
                                                  score=0.9, severity=Severity.high, tier=2, source_module="anomaly"), camera_id="cam01", ts=1.0, status="confirmed")
        ctx.store.put("identity", "P1", {"global_id": "P1", "from": who}, global_id="P1", status="confirmed")
    app = create_multisite_app([ctx_a, ctx_b], start_live=False)
    from parallax.core import sitetime

    for sub in app.state.apps.values():
        # Reads the wall clock the way claim texts and clip labels do, inside a request of that site.
        sub.add_api_route("/api/health/clock", lambda: {"zone": sitetime.site_timezone_name(), "hour": sitetime.local(0).hour})
        sub.router.routes.insert(0, sub.router.routes.pop())  # ahead of the web app's catch-all route
    for name, roles, on in (("opa01", ["operator"], "meva_a"), ("viewa1", ["viewer"], "meva_a"), ("sadm01", ["site_admin"], "meva_a"), ("admin1", ["admin"], "*")):
        A.create_user(ctx_a, name, PASSWORD, roles, on=on)
    client = TestClient(app)
    tokens = {n: client.post("/api/auth/login", json={"pseudonym": n, "password": PASSWORD}).json()["token"] for n in ("opa01", "viewa1", "sadm01", "admin1")}
    return client, tokens


def _get(served, who, path, **params):
    client, tokens = served
    return client.get(path, params=params, headers={"Authorization": f"Bearer {tokens[who]}"})


def test_an_operator_of_site_a_sees_nothing_of_site_b(served):
    assert [e["event_id"] for e in _get(served, "opa01", "/api/events", site="meva_a").json()] == ["ev-a"]
    for path in ("/api/events", "/api/cameras", "/api/identities", "/api/tracklets", "/api/activity", "/api/cases"):
        assert _get(served, "opa01", path, site="chirla_b").status_code == 403, path
    assert [s["site_id"] for s in _get(served, "opa01", "/api/sites").json()] == ["meva_a"]
    client, tokens = served
    with pytest.raises(Exception):
        with client.websocket_connect(f"/ws?site=chirla_b&token={tokens['opa01']}") as ws:
            ws.receive_json()


def test_the_same_id_on_two_sites_names_two_people(served):
    a = _get(served, "admin1", "/api/identities/P1", site="meva_a").json()
    b = _get(served, "admin1", "/api/identities/P1", site="chirla_b").json()
    assert a["identity"]["from"] == "a" and b["identity"]["from"] == "b"
    assert a["identity"]["visits"] == 0 and b["identity"]["visits"] == 0  # no intervals stored in this fixture
    assert [s["site_id"] for s in _get(served, "admin1", "/api/sites").json()] == ["meva_a", "chirla_b"]


def test_the_site_cookie_chooses_the_site_when_no_parameter_does(served):
    client, tokens = served
    r = client.get("/api/events", headers={"Authorization": f"Bearer {tokens['admin1']}", "Cookie": "parallax_site=chirla_b"})
    assert [e["event_id"] for e in r.json()] == ["ev-b"]
    # Without either, the first site answers.
    assert [e["event_id"] for e in _get(served, "admin1", "/api/events").json()] == ["ev-a"]
    assert _get(served, "admin1", "/api/events", site="nowhere").status_code == 404


def test_viewer_reads_but_changes_nothing(served):
    client, tokens = served
    h = {"Authorization": f"Bearer {tokens['viewa1']}"}
    assert client.get("/api/events", params={"site": "meva_a"}, headers=h).status_code == 200
    assert client.post("/api/events/ev-a/ack", params={"site": "meva_a"}, json={"operator": "viewa1"}, headers=h).status_code == 403
    assert client.post("/api/ask", params={"site": "meva_a"}, json={"question": "Who fell?"}, headers=h).status_code == 403


def test_site_admin_runs_their_site_but_not_accounts_or_other_sites(served):
    assert _get(served, "sadm01", "/api/eval/runs", site="meva_a").status_code == 200
    assert _get(served, "sadm01", "/api/users", site="meva_a").status_code == 403
    assert _get(served, "sadm01", "/api/eval/runs", site="chirla_b").status_code == 403
    assert _get(served, "sadm01", "/api/events", site="chirla_b").status_code == 403
    assert _get(served, "admin1", "/api/users", site="meva_a").status_code == 200
    me = _get(served, "sadm01", "/api/auth/me", site="meva_a").json()
    assert "site_admin" in me["roles"] and me["site_roles"] == {"meva_a": ["site_admin"]}


def test_each_site_reads_wall_clock_times_in_its_own_zone(served):
    # Both sites were loaded into one process; the last one loaded used to set the zone for both.
    a = _get(served, "admin1", "/api/health/clock", site="meva_a").json()
    b = _get(served, "admin1", "/api/health/clock", site="chirla_b").json()
    assert a == {"zone": "Asia/Karachi", "hour": 5} and b == {"zone": "Etc/GMT+4", "hour": 20}


def test_a_records_only_site_is_served_beside_footage_without_a_live_pipeline(tmp_path):
    from parallax.api.multisite import records_only
    from parallax.core.config import load_settings
    from parallax.demo.run import ensure_footage

    settings = load_settings("configs/sites/demo_classes.yaml")
    assert ensure_footage(settings) == []

    class Ctx:
        pass

    c = Ctx()
    c.settings = settings
    assert records_only(c)
    c.settings = load_settings("configs/sites/demo.yaml")
    assert not records_only(c)
