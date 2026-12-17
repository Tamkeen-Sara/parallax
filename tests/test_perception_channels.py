"""run_channels: the shared per-frame channel loop a full build_cache run and the quick
build_window_cache.py script both use, so a window cache is not silently missing a channel
(such as face) that a full cache would have run."""

from __future__ import annotations

import numpy as np

from parallax.perception.channels import run_channels


class _FakeChannel:
    """Records a (vec, score) for every box it is asked about, so the test can see which rows
    run_channels actually sent it."""

    name = "fake"
    every_s = 1.0
    model = "fake-model"

    def __init__(self):
        self.calls: list[list[list[float]]] = []

    def __call__(self, image, boxes):
        self.calls.append(boxes)
        return [{"vec": np.array([1.0, 0.0], dtype=np.float32)} for _ in boxes]


def test_run_channels_packs_a_record_per_box_on_the_first_look():
    ch = _FakeChannel()
    last_look: dict = {}
    out = run_channels([ch], "cr01", 0.0, [10, 11], [[0, 0, 10, 10], [5, 5, 15, 15]], np.zeros((20, 20, 3)), last_look)
    assert out["fake"]["rows"] == [0, 1]
    assert ch.calls == [[[0, 0, 10, 10], [5, 5, 15, 15]]]


def test_run_channels_skips_a_track_looked_at_recently():
    ch = _FakeChannel()
    last_look: dict = {}
    run_channels([ch], "cr01", 0.0, [10], [[0, 0, 10, 10]], np.zeros((20, 20, 3)), last_look)
    out = run_channels([ch], "cr01", 0.5, [10], [[0, 0, 10, 10]], np.zeros((20, 20, 3)), last_look)
    assert out == {}
    assert len(ch.calls) == 1, "the second look is inside every_s, so the channel is not called again"


def test_run_channels_looks_again_once_every_s_has_passed():
    ch = _FakeChannel()
    last_look: dict = {}
    run_channels([ch], "cr01", 0.0, [10], [[0, 0, 10, 10]], np.zeros((20, 20, 3)), last_look)
    out = run_channels([ch], "cr01", 1.5, [10], [[0, 0, 10, 10]], np.zeros((20, 20, 3)), last_look)
    assert out["fake"]["rows"] == [0]
    assert len(ch.calls) == 2


def test_run_channels_tracks_cadence_per_camera_and_track_id_separately():
    ch = _FakeChannel()
    last_look: dict = {}
    run_channels([ch], "cr01", 0.0, [10], [[0, 0, 10, 10]], np.zeros((20, 20, 3)), last_look)
    # Same track id, different camera: a fresh look, not skipped as the same track.
    out = run_channels([ch], "cr02", 0.1, [10], [[0, 0, 10, 10]], np.zeros((20, 20, 3)), last_look)
    assert out["fake"]["rows"] == [0]


def test_run_channels_with_no_channels_returns_nothing():
    assert run_channels([], "cr01", 0.0, [10], [[0, 0, 10, 10]], np.zeros((20, 20, 3)), {}) == {}
