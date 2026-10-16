"""Long stays in one camera are cut into chunks that carry one identity forward."""

import numpy as np

from parallax.core.config import ReIDConfig
from parallax.core.schemas import BBox, Observation
from parallax.modules.reid.gait import build_gait
from parallax.modules.reid.tracklets import TrackletBuilder


def _obs(t: float, frame: int) -> Observation:
    return Observation(camera_id="cam01", frame_idx=frame, ts=t, local_track_id=7, bbox=BBox(x1=10, y1=10, x2=60, y2=170), score=0.9)


def _run(max_seconds: float, seconds: float = 10.0, fps: int = 5):
    b = TrackletBuilder(ReIDConfig(max_tracklet_seconds=max_seconds), build_gait(None), fps)
    emb = np.ones((1, 8), np.float32) / np.sqrt(8)
    crop = np.zeros((32, 16, 3), np.uint8)
    closed = []
    for i in range(int(seconds * fps)):
        closed += b.update([_obs(1000.0 + i / fps, i * 6)], [crop], emb)
    return closed, b


def test_long_stay_is_cut_into_linked_chunks():
    closed, b = _run(max_seconds=3.0)
    assert len(closed) == 3
    assert closed[0].prev_tracklet is None
    assert [c.prev_tracklet for c in closed[1:]] == [closed[0].tracklet_id, closed[1].tracklet_id]
    assert b.active[("cam01", 7)].prev_tracklet == closed[-1].tracklet_id
    assert all(c.last_ts - c.start_ts < 3.0 for c in closed)


def test_reserved_id_is_used_only_when_the_person_turns_out_new():
    from parallax.modules.reid.gallery import Gallery

    g = Gallery(ReIDConfig(), build_gait(None))
    shown = g.reserve_gid()
    other = g.reserve_gid()
    assert (shown, other) == ("P1", "P2")
    # Verdict "unknown": the identity is created with the id the operator already saw.
    assert g.new_identity(0.0, shown).gid == "P1"
    # A reserved number is never handed out twice, even if creation is asked for it again.
    assert g.new_identity(1.0, shown).gid == "P3"
    assert g.new_identity(2.0).gid == "P4"


def test_chunking_off_keeps_one_tracklet():
    closed, b = _run(max_seconds=0.0)
    assert closed == []
    assert b.active[("cam01", 7)].n == 50
