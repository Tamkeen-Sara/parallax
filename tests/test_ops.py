"""Nightly jobs, retention and snapshots (plan Task 2.5)."""

from __future__ import annotations

import datetime as dt
import os
import time
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from parallax.cli.ops_cmd import ops_app
from parallax.ops.nightly import run_nightly, seconds_until
from parallax.ops.retention import RetentionError, run_retention
from parallax.ops.snapshot import restore_snapshot, take_snapshot
from tests.test_annotation_engine import make_ctx


def aged(path: Path, hours: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * 10)
    t = time.time() - hours * 3600
    os.utime(path, (t, t))
    return path


def test_retention_refuses_any_path_under_the_footage_root(tmp_path):
    footage = tmp_path / "footage"
    video = aged(footage / "F01" / "old.mp4", 1000)
    with pytest.raises(RetentionError, match="work area only"):
        run_retention([{"path": str(footage / "F01"), "max_age_hours": 1}], [footage])
    with pytest.raises(RetentionError):
        run_retention([{"path": str(footage), "max_age_hours": 1}], [footage])
    assert video.exists(), "nothing may be deleted when a rule points at footage"
    cfg = tmp_path / "nightly.yaml"
    cfg.write_text(yaml.safe_dump({"footage_root": str(footage), "retention": [{"path": str(footage), "max_age_hours": 1}]}))
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({"store": {"url": f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
                                              "eventlog_path": str(tmp_path / "log.jsonl"), "evidence_dir": str(tmp_path / "ev"),
                                              "artifacts_dir": str(tmp_path / "art")}}))
    res = CliRunner().invoke(ops_app, ["retention", "--config", str(cfg), "--site", str(site)])
    assert res.exit_code == 2 and video.exists()


def test_retention_deletes_old_work_files_and_keeps_referenced_ones(tmp_path):
    ctx = make_ctx(tmp_path)
    ev = tmp_path / "evidence"
    old = aged(ev / "clips" / "old.webm", 200)
    cited = aged(ev / "clips" / "cited.webm", 200)
    fresh = aged(ev / "clips" / "fresh.webm", 2)
    ctx.store.put("event", "e1", {"event_id": "e1", "evidence_refs": ["clips/cited.webm"]})
    r = run_retention([{"path": str(ev / "clips"), "max_age_hours": 168, "refs_relative_to": str(ev)}], [tmp_path / "footage"], ctx)
    assert r["deleted"] == 1 and r["kept_referenced"] == 1
    assert not old.exists() and cited.exists() and fresh.exists()
    assert ctx.log.records(kind="ops.retention")
    assert run_retention([{"path": str(ev / "clips"), "max_age_hours": 0}], [], ctx, dry_run=True)["deleted"] >= 1
    assert fresh.exists(), "a dry run deletes nothing"


@pytest.mark.sqlite_only
def test_snapshot_and_restore_round_trip(tmp_path):
    ctx = make_ctx(tmp_path)
    ctx.store.put("note", "a", {"v": 1})
    ctx.log.append("test", "t", {"x": 1})
    snap = take_snapshot(ctx.settings, tmp_path / "snaps", keep=2, ctx=ctx)
    ctx.store.put("note", "a", {"v": 2})
    for _ in range(3):
        take_snapshot(ctx.settings, tmp_path / "snaps", keep=2)
    assert len(list((tmp_path / "snaps").iterdir())) == 2, "only the newest snapshots are kept"
    assert not snap.exists()
    latest = sorted((tmp_path / "snaps").iterdir())[-1]
    ctx.store.put("note", "a", {"v": 3})
    ctx.store.engine.dispose()
    res = restore_snapshot(ctx.settings, latest)
    assert res["log_ok"]
    from parallax.core.store import Store

    assert Store(ctx.settings.store.url, ctx.settings.store.evidence_dir, site_id=ctx.settings.site).get("note", "a")["v"] == 2


def test_nightly_logs_every_job_and_continues_after_a_failure(tmp_path):
    ctx = make_ctx(tmp_path)
    ran = []

    def boom():
        raise RuntimeError("index failed")

    fns = {"index": boom, "prescreen": lambda: ran.append("p") or {"screened_now": 0},
           "snapshot": lambda: ran.append("s") or "snap"}
    res = run_nightly({"jobs": ["index", "prescreen", "snapshot"]}, ctx, fns)
    assert [r["ok"] for r in res] == [False, True, True] and ran == ["p", "s"]
    finished = ctx.log.records(kind="ops.job_finished")
    assert [f["payload"]["job"] for f in finished] == ["index", "prescreen", "snapshot"]
    assert "index failed" in finished[0]["payload"]["error"]
    assert seconds_until("02:00", dt.datetime(2026, 11, 10, 1, 0)) == 3600
    assert seconds_until("02:00", dt.datetime(2026, 11, 10, 3, 0)) == 23 * 3600
