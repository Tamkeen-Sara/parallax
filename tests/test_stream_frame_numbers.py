"""A live stream's frame numbers never repeat across restarts, so tracklet names, which include the
start frame, cannot collide with those of an earlier run. A recorded file still counts from 0."""

from __future__ import annotations

import numpy as np

from parallax.core.schemas import Camera
from parallax.perception import video


class FakeCapture:
    def __init__(self, source):
        self.source = source

    def isOpened(self):
        return True

    def get(self, prop):
        return 10.0 if prop == video.cv2.CAP_PROP_FPS else 0

    def grab(self):
        return True

    def read(self):
        return True, np.zeros((8, 8, 3), np.uint8)

    def release(self):
        pass


def test_a_restarted_stream_numbers_its_frames_after_the_earlier_run(monkeypatch):
    monkeypatch.setattr(video.cv2, "VideoCapture", FakeCapture)
    clock = [1_800_000_000.0]
    monkeypatch.setattr(video.time, "time", lambda: clock[0])
    cam = Camera(camera_id="live1", name="Live 1", source="rtsp://camera.lab/stream")
    first = video.Feed(cam, sample_fps=10.0).read()
    clock[0] += 60.0  # the server restarts a minute later
    second = video.Feed(cam, sample_fps=10.0).read()
    assert first.frame_idx == 18_000_000_000
    assert second.frame_idx == first.frame_idx + 600


def test_a_recorded_file_still_counts_from_zero(monkeypatch):
    monkeypatch.setattr(video.cv2, "VideoCapture", FakeCapture)
    cam = Camera(camera_id="rec1", name="Recorded 1", source="data/x_20260917T093000.mp4")
    assert video.Feed(cam, sample_fps=10.0).read().frame_idx == 0
