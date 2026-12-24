"""F2: deterministic replay (docs/mvp/PHASE_A_SPEC.md).

Two replay runs of the same site give identical identities and an identical event digest, and
playing stored footage again changes nothing that was already stored.
"""

from pathlib import Path

import pytest
import yaml

from parallax.core.config import load_settings
from parallax.core.context import Context
from parallax.core.ids import stable_id
from parallax.demo.run import calibrate_site, ensure_footage, run_demo
from parallax.live.digest import event_rows, run_digest


def _site(root: Path, calibration: Path, **live) -> str:
    vids = Path("data/demo/videos")
    if not (vids / "index.json").exists():
        from parallax.demo.synthetic import generate

        generate(vids)
    cfg = yaml.safe_load(Path("configs/sites/demo.yaml").read_text())
    root.mkdir(parents=True, exist_ok=True)
    cfg["store"] = {
        "url": f"sqlite:///{root}/p.db",
        "evidence_dir": str(root / "evidence"),
        "eventlog_path": str(root / "log.jsonl"),
        "artifacts_dir": str(root / "artifacts"),
    }
    cfg["reid"]["site_calibration"] = str(calibration)
    cfg["agent"] = {"provider": "scripted", "fallback_provider": None}
    cfg.setdefault("live", {}).update(live)
    p = root / "site.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


@pytest.fixture(scope="module")
def calibration(tmp_path_factory):
    root = tmp_path_factory.mktemp("cal")
    cal = root / "cal.json"
    site = _site(root / "site", cal)
    ensure_footage(load_settings(site))
    calibrate_site(site)
    return cal


def _event_cases(store) -> list[tuple]:
    return sorted((c["case_id"], c.get("event_id"), c.get("verdict")) for c in store.query("case", limit=100000) if c.get("origin") == "event")


def test_two_replay_runs_give_identical_ids_and_events(tmp_path, calibration):
    a = run_demo(_site(tmp_path / "a", calibration))
    b = run_demo(_site(tmp_path / "b", calibration))
    da, db = a["digest"], b["digest"]
    print("run digests", da, db)
    assert da["events"] > 0 and da["tracklets"] > 0
    assert da == db
    sa, sb = Context.load(_site(tmp_path / "a", calibration)).store, Context.load(_site(tmp_path / "b", calibration)).store
    assert _event_cases(sa) == _event_cases(sb) and _event_cases(sa)
    sa.engine.dispose()
    sb.engine.dispose()


def test_replaying_stored_footage_changes_nothing(tmp_path, calibration):
    site = _site(tmp_path / "s", calibration)
    run_demo(site)
    ctx = Context.load(site)
    before = run_digest(ctx.store)
    cases_before = _event_cases(ctx.store)
    activity_before = sorted((d["camera_id"], d["window_start"], d["text"], d["detail_hash"]) for d in ctx.store.query("activity", limit=100000))
    alerts_before = len(ctx.log.records(kind="alert_sent"))
    ctx.store.engine.dispose()

    run_demo(site, reset=False)
    ctx = Context.load(site)
    after = run_digest(ctx.store)
    activity_after = sorted((d["camera_id"], d["window_start"], d["text"], d["detail_hash"]) for d in ctx.store.query("activity", limit=100000))
    recognised = ctx.log.records(kind="event_replay_recognised")
    assert after == before, "a second pass over stored footage changed the stored identities or events"
    assert _event_cases(ctx.store) == cases_before, "a second pass opened new cases"
    assert activity_after == activity_before, "a second pass changed the activity log"
    assert len(ctx.log.records(kind="alert_sent")) == alerts_before, "a second pass sent alerts again"
    assert len(recognised) == before["events"]
    ctx.store.engine.dispose()


def test_a_looped_replay_keeps_real_time_and_adds_nothing_on_its_second_pass(tmp_path, calibration):
    from parallax.live.runtime import Runtime

    settings = load_settings(_site(tmp_path / "loop", calibration, mode="replay", realtime=False, loop=True))
    ctx = Context.from_settings(settings)
    rt = Runtime(ctx)
    settings.cameras = rt.sessions()[0][:1]
    ends: list[float] = []
    snapshots: list[dict] = []
    play = rt._play_once

    def two_passes(live_cfg, passes):
        play(live_cfg, passes)
        ends.append(rt.sim_time)
        snapshots.append(run_digest(ctx.store))
        if passes >= 1:
            rt.stop()

    rt._play_once = two_passes
    rt.run()
    assert len(ends) == 2 and snapshots[0]["tracklets"] > 0
    # The second pass ends at the same recorder time as the first: no time shift.
    assert ends[1] == pytest.approx(ends[0])
    assert snapshots[1] == snapshots[0], "the second pass of a loop stored new people or events"
    assert ctx.log.records(kind="reid_replay_pass")
    ctx.store.engine.dispose()


def _frames(site: str) -> tuple[int, int, dict]:
    from parallax.live.runtime import Runtime

    settings = load_settings(site)
    ctx = Context.from_settings(settings)
    rt = Runtime(ctx)
    settings.cameras = rt.sessions()[0][:1]  # one camera of day 1 keeps the test short
    rt.run()
    rt.stop()
    start = [r for r in ctx.log.records(kind="live_start")][-1]["payload"]
    out = sum(rt.metrics["frames"].values()), rt.metrics["dropped"], start
    ctx.store.engine.dispose()
    return out


def test_replay_never_skips_a_frame_and_realtime_does_when_behind(tmp_path, calibration):
    played, dropped, start = _frames(_site(tmp_path / "replay", calibration, mode="replay", realtime=True, speed=200.0, seed=7))
    assert dropped == 0 and played > 0
    assert start["mode"] == "replay" and start["seed"] == 7
    live_played, live_dropped, _ = _frames(_site(tmp_path / "live", calibration, mode="realtime", realtime=True, speed=200.0))
    assert live_dropped > 0, "processing at 200 times real speed should fall behind and drop frames"
    assert live_played + live_dropped == played


def test_the_wall_shows_the_servers_frame_time(tmp_path, calibration):
    from fastapi.testclient import TestClient

    from parallax.api.app import create_app
    from parallax.live.runtime import Runtime

    settings = load_settings(_site(tmp_path / "wall", calibration, realtime=False))
    settings.auth.required = False  # this test is about the frame time, not sign in
    ctx = Context.from_settings(settings)
    rt = Runtime(ctx)
    settings.cameras = rt.sessions()[0][:1]
    rt.run()
    cam = settings.cameras[0].camera_id
    client = TestClient(create_app(ctx, runtime=rt, start_live=False))
    row = next(r for r in client.get("/api/cameras").json() if r["camera_id"] == cam)
    assert row["frame_ts"] == rt.latest_ts[cam] and row["frame_idx"] == rt.latest_frame_idx[cam] and row["mode"] == "replay"
    snap = client.get(f"/api/snapshot/{cam}")
    assert snap.status_code == 200 and float(snap.headers["X-Frame-Ts"]) == pytest.approx(rt.latest_ts[cam], abs=1e-3)
    # The raw frame a camera's own detail view draws its own boxes over: no box or label baked
    # in, larger than the wall tile's jpeg, and its own pixel size given as headers so a client
    # side overlay drawn from live track data lines up with it exactly.
    raw = client.get(f"/api/snapshot/{cam}/raw")
    assert raw.status_code == 200 and raw.content != snap.content
    assert int(raw.headers["X-Frame-Width"]) > 0 and int(raw.headers["X-Frame-Height"]) > 0
    assert float(raw.headers["X-Frame-Ts"]) == pytest.approx(rt.latest_ts[cam], abs=1e-3)
    # A camera with no frame yet answers "nothing yet", not an error; an unknown camera is an error.
    rt.latest_jpeg.pop(cam)
    rt.latest_frame.pop(cam)
    waiting = client.get(f"/api/snapshot/{cam}")
    assert waiting.status_code == 204 and waiting.headers["X-Frame-State"] == "waiting"
    waiting_raw = client.get(f"/api/snapshot/{cam}/raw")
    assert waiting_raw.status_code == 204 and waiting_raw.headers["X-Frame-State"] == "waiting"
    assert client.get("/api/snapshot/no-such-camera").status_code == 404
    assert client.get("/api/snapshot/no-such-camera/raw").status_code == 404
    # The same rule holds for a stored recording: none yet is an empty answer, not an error.
    clips = Path(settings.store.evidence_dir) / "clips"
    for p in clips.glob("*.webm") if clips.is_dir() else []:
        p.unlink()
    assert client.get(f"/api/live/playback?camera_id={cam}").status_code == 204
    assert client.get("/api/live/playback?camera_id=no-such-camera").status_code == 404
    rt.stop()
    ctx.store.engine.dispose()


def test_event_ids_name_the_footage_not_the_tracker():
    from parallax.modules.anomaly.module import _cell

    a = stable_id("ev", "cam1", "fall", 1000.25, _cell([100, 50, 140, 170]))
    assert a == stable_id("ev", "cam1", "fall", 1000.25, _cell([101, 51, 141, 171]))
    assert a != stable_id("ev", "cam1", "fall", 1000.30, _cell([100, 50, 140, 170]))
    assert a != stable_id("ev", "cam2", "fall", 1000.25, _cell([100, 50, 140, 170]))


def test_event_digest_ignores_operator_acknowledgement():
    class Fake:
        def __init__(self, ack):
            self.docs = [{"event_id": "ev-1", "kind": "fall", "camera_id": "c", "ts_start": 1.0, "ts_end": 2.0, "status": "confirmed",
                          "severity": "high", "tier": 2, "score": 0.9, "tracklet_ids": [], "payload": {"acked_by": ack, "acked_at": 5.0} if ack else {}}]

        def query(self, kind, **kw):
            return self.docs if kind == "event" else []

    assert event_rows(Fake("op1")) == event_rows(Fake(None))


def test_a_module_that_fails_on_one_frame_does_not_stop_the_live_pipeline(tmp_path, calibration):
    from parallax.live.runtime import Runtime

    settings = load_settings(_site(tmp_path / "fail", calibration, mode="replay", realtime=False, loop=False))
    ctx = Context.from_settings(settings)
    rt = Runtime(ctx)
    settings.cameras = rt.sessions()[0][:1]
    real = rt.anomaly.on_frame
    calls = {"n": 0}

    def flaky(fc):
        calls["n"] += 1
        if calls["n"] == 3:
            raise TypeError("a bug in one check")
        return real(fc)

    rt.anomaly.on_frame = flaky
    rt.run()
    assert rt.metrics["frame_errors"] == 1
    assert calls["n"] > 3, "frames after the failing one were not processed"
    failed = ctx.log.records(kind="live_frame_failed")
    assert len(failed) == 1 and "TypeError" in failed[0]["payload"]["error"]
    ctx.store.engine.dispose()
