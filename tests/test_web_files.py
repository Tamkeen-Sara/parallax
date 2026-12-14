"""The server sends the built web app and nothing else from the machine it runs on."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from parallax.api import app as app_mod
from parallax.core.store import Store, path_inside

SECRET = "KEY=do-not-serve"


@pytest.fixture
def web(tmp_path, monkeypatch):
    dist = tmp_path / "project" / "frontend" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<title>Parallax</title>", encoding="utf-8")
    (dist / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    (dist / "assets" / "index-abc.js").write_text("let a = 1;\n" * 500, encoding="utf-8")
    (tmp_path / "project" / "secret.env").write_text(SECRET, encoding="utf-8")
    (tmp_path / "project" / "frontend" / "dist-old").mkdir()
    (tmp_path / "project" / "frontend" / "dist-old" / "secret.env").write_text(SECRET, encoding="utf-8")
    monkeypatch.setattr(app_mod, "FRONTEND_DIST", dist)
    runtime = SimpleNamespace(cameras={}, latest_jpeg={}, finished=True, running=False)
    return TestClient(app_mod.create_app(ctx=None, runtime=runtime, start_live=False)), tmp_path / "project"


def test_a_path_never_leaves_the_built_app(web):
    client, project = web
    secret = project / "secret.env"
    paths = [
        "/..%2f..%2fsecret.env",
        "/..%5c..%5csecret.env",
        "/%2e%2e%2f%2e%2e%2fsecret.env",
        "/..%2fdist-old%2fsecret.env",
        "/" + secret.as_posix(),
        "/" + str(secret).replace("\\", "%5c"),
        "/%2f" + secret.as_posix().lstrip("/"),
        "/assets/..%2f..%2f..%2fsecret.env",
        "/assets/..%5c..%5c..%5csecret.env",
        "/bad%00name",
    ]
    for path in paths:
        assert SECRET not in client.get(path).text, path


def test_pages_and_files_of_the_app_still_open(web):
    client, _ = web
    assert "Parallax" in client.get("/").text
    assert "Parallax" in client.get("/monitor/alerts").text
    assert client.get("/favicon.svg").text == "<svg/>"


def test_scripts_are_compressed_and_kept_by_the_browser(web):
    client, _ = web
    r = client.get("/assets/index-abc.js", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers["content-encoding"] == "gzip"
    assert "immutable" in r.headers["cache-control"]


def test_evidence_folder_check_is_not_a_text_prefix(tmp_path):
    store = Store.__new__(Store)
    store.evidence_dir = tmp_path / "evidence"
    (tmp_path / "evidence-private").mkdir()
    with pytest.raises(ValueError):
        store.evidence_path("../evidence-private/x.jpg")


def test_a_network_path_is_refused_without_looking_it_up(tmp_path, monkeypatch):
    def touched(self, *args, **kwargs):
        raise AssertionError("the disk was touched before the path was checked")

    monkeypatch.setattr("pathlib.Path.resolve", touched)
    for name in ("//other-machine/share/x", "../x", "a/../../x"):
        assert path_inside(tmp_path, name) is None


def test_files_inside_the_folder_are_found(tmp_path):
    assert path_inside(tmp_path, "crops/a.jpg") == (tmp_path / "crops" / "a.jpg").resolve()
    assert path_inside(tmp_path, "crops/../a.jpg") == (tmp_path / "a.jpg").resolve()
