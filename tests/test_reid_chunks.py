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


class _CountingGait:
    name = "counting"

    def __init__(self):
        self.calls = 0

    def encode(self, kps, fps):
        self.calls += 1
        return np.full(4, float(len(kps)), np.float32)


def _walking_segment(b: TrackletBuilder, frames: int):
    from parallax.modules.reid.tracklets import _Segment

    seg = _Segment("cam01", 7, 1, 0, 1000.0, 1000.0)
    for i in range(frames):
        seg.n += 1
        seg.ts.append(1000.0 + i / 5)
        seg.boxes.append([10, 10, 60, 170])
        seg.scores.append(0.9)
        seg.occl.append(0.0)
        seg.kps.append(np.concatenate([np.random.default_rng(i).random((17, 2)) * 50, np.ones((17, 1))], 1).astype(np.float32))
    seg.kept_emb.append(np.ones(8, np.float32) / np.sqrt(8))
    seg.kept_q.append(1.0)
    seg.clean_n = frames
    return seg


def test_live_labels_reuse_gait_until_the_sequence_grows_by_half(monkeypatch):
    import parallax.modules.reid.tracklets as T

    monkeypatch.setattr(T, "walking_mask", lambda seq: np.ones(len(seq), bool))
    gait = _CountingGait()
    b = TrackletBuilder(ReIDConfig(), gait, 5)
    seg = _walking_segment(b, 20)
    first = b.finalize(seg, live=True)
    assert gait.calls == 1 and first.gait[0] == 20.0
    # Grown from 20 to 29 frames, under half again: the live label reuses the vector.
    for n in range(21, 30):
        more = _walking_segment(b, n)
        seg.kps, seg.n = more.kps, n
        assert b.finalize(seg, live=True).gait[0] == 20.0
    assert gait.calls == 1
    seg.kps = _walking_segment(b, 30).kps
    assert b.finalize(seg, live=True).gait[0] == 30.0 and gait.calls == 2
    # The final decision always encodes the whole sequence.
    seg.kps = _walking_segment(b, 31).kps
    assert b.finalize(seg).gait[0] == 31.0 and gait.calls == 3
