"""The MJPEG camera stream must end once playback has finished, so it never holds a worker thread."""

import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

from parallax.api.app import create_app


def _runtime(latest_jpeg: dict[str, bytes]) -> SimpleNamespace:
    return SimpleNamespace(
        cameras={"cam01": object()},
        latest_jpeg=latest_jpeg,
        frame_cond=threading.Condition(),
        finished=True,
        running=False,
        stop_flag=threading.Event(),
    )


def test_stream_sends_final_frame_and_ends_after_playback():
    app = create_app(ctx=None, runtime=_runtime({"cam01": b"JPEGDATA"}), start_live=False)
    t0 = time.monotonic()
    r = TestClient(app).get("/api/stream/cam01")
    assert r.status_code == 200
    assert r.content.count(b"--frame") == 1
    assert b"JPEGDATA" in r.content
    assert time.monotonic() - t0 < 5


def test_stream_without_frames_ends_after_playback():
    app = create_app(ctx=None, runtime=_runtime({}), start_live=False)
    t0 = time.monotonic()
    r = TestClient(app).get("/api/stream/cam01")
    assert r.status_code == 200
    assert r.content == b""
    assert time.monotonic() - t0 < 5
