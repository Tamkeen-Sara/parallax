"""The Prometheus page: labelled samples per site, camera and stage, model versions, and the scrape token."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient

from parallax.api import auth as A
from parallax.api.app import create_app
from parallax.api.metrics import site_metrics_text
from tests.test_annotation_engine import make_ctx


def _runtime():
    reid = SimpleNamespace(embedder=SimpleNamespace(name="onnx:clip@v1"), gait=SimpleNamespace(name="heuristic-gait"), calibration_source="bundle")
    live = {"running": True, "fps": {"G326": 4.8}, "frames": {"G326": 120}, "latency_ms": {"detect": 41.5, "reid": 3.2, "total": 60.0},
            "tier_counts": {"tier1": 10, "escalated": 2, "tier3": 1}, "escalation_rate": 0.2, "queue": 0, "cases": 1, "alerts": 3,
            "reid": {"identities": 7, "thresholds": {"tau_accept": 0.88, "tau_reject": 0.72, "margin": 0.29}}}
    return SimpleNamespace(cameras={"G326": object()}, latest_jpeg={}, frame_cond=threading.Condition(), finished=True, running=False,
                           stop_flag=threading.Event(), reid=reid, live_metrics=lambda: live)


def test_page_has_labels_for_site_camera_stage_and_models(tmp_path):
    ctx = make_ctx(tmp_path)
    text = site_metrics_text(ctx, _runtime())
    site = ctx.settings.site
    assert f'parallax_camera_fps{{site="{site}",camera="G326"}} 4.8' in text
    assert f'parallax_stage_latency_ms{{site="{site}",stage="detect"}} 41.5' in text
    assert f'parallax_tier_total{{site="{site}",tier="escalated"}} 2' in text
    assert "# TYPE parallax_tier_total counter" in text
    assert 'name="onnx:clip@v1"' in text and "parallax_model_info{" in text
    assert f'parallax_reid_threshold{{site="{site}",which="tau_accept"}} 0.88' in text


def test_scrape_token_opens_metrics_only(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path)
    ctx.settings.auth.required = True
    A.create_user(ctx, "admin01", "a long passphrase 1", ["admin"])
    token_file = tmp_path / "metrics_token"
    token_file.write_text("s3cret-token\n")
    monkeypatch.setenv("PARALLAX_METRICS_TOKEN_FILE", str(token_file))
    monkeypatch.delenv("PARALLAX_METRICS_TOKEN", raising=False)
    client = TestClient(create_app(ctx, runtime=_runtime(), start_live=False))
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = client.get("/metrics", headers={"Authorization": "Bearer s3cret-token"})
    assert ok.status_code == 200 and "parallax_up" in ok.text
    # The scrape token is not a session: it opens nothing else.
    assert client.get("/api/events", headers={"Authorization": "Bearer s3cret-token"}).status_code == 401


def test_no_token_configured_means_no_token_accepted(monkeypatch):
    monkeypatch.delenv("PARALLAX_METRICS_TOKEN", raising=False)
    monkeypatch.delenv("PARALLAX_METRICS_TOKEN_FILE", raising=False)
    assert not A.metrics_token_ok("Bearer ")
    assert not A.metrics_token_ok(None)
