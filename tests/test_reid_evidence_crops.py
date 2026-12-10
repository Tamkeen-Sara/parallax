"""Person pictures kept for review, and which frames count as clean enough to enrol from."""

import numpy as np

from parallax.core.config import ReIDConfig
from parallax.core.schemas import BBox, Observation
from parallax.modules.reid.gait import build_gait
from parallax.modules.reid.module import evidence_crop
from parallax.modules.reid.tracklets import TrackletBuilder


def test_a_large_crop_is_shrunk_to_the_height_and_keeps_its_shape():
    out = evidence_crop(np.zeros((600, 200, 3), np.uint8), 256)
    assert out.shape[:2] == (256, 85)


def test_a_small_crop_is_never_enlarged():
    img = np.zeros((90, 40, 3), np.uint8)
    assert evidence_crop(img, 256).shape == img.shape


def _pair(t: float, frame: int, other_x1: float) -> list[Observation]:
    """Person 7 with a second person whose box covers part of theirs."""
    me = Observation(camera_id="cam01", frame_idx=frame, ts=t, local_track_id=7, bbox=BBox(x1=0, y1=0, x2=100, y2=200), score=0.9)
    other = Observation(camera_id="cam01", frame_idx=frame, ts=t, local_track_id=8, bbox=BBox(x1=other_x1, y1=0, x2=other_x1 + 100, y2=200), score=0.9)
    return [me, other]


def _clean_frames(limit: float) -> int:
    b = TrackletBuilder(ReIDConfig(clean_max_occlusion=limit), build_gait(None), 5)
    emb = np.ones((2, 8), np.float32) / np.sqrt(8)
    crop = np.zeros((32, 16, 3), np.uint8)
    for i in range(5):
        # The second person covers 20 percent of person 7's box.
        b.update(_pair(1000.0 + i / 5, i, 80.0), [crop, crop], emb)
    return b.active[("cam01", 7)].clean_n


def test_the_overlap_limit_decides_which_frames_are_clean():
    assert _clean_frames(0.25) == 5
    assert _clean_frames(0.10) == 0
