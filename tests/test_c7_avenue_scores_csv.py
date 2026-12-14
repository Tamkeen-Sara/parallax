"""The Avenue rescoring script: nearest neighbour distances and per frame scores, as in the C7 kernel."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("c7_scores", Path(__file__).resolve().parents[1] / "scripts/c7_avenue_scores_csv.py")
c7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c7)


def test_nearest_neighbour_can_skip_its_own_clip():
    ref = np.array([[0.0], [1.0], [5.0]], dtype=np.float32)
    clips = np.array([0, 0, 1])
    d = c7.nn_dist(ref, clips, ref, clips, exclude_same_clip=True)
    assert np.allclose(d, [5.0, 4.0, 4.0])
    assert np.allclose(c7.nn_dist(ref, clips, ref, clips, exclude_same_clip=False), 0.0)


def test_frame_score_is_the_sum_of_the_largest_normalised_object_score_per_feature():
    s_tr = {f: np.array([0.0, 10.0]) for f in c7.FEATS}
    te = {"video": np.array([0, 0, 0]), "frame": np.array([0, 0, 2])}
    s_te = {f: np.array([2.0, 8.0, 5.0]) for f in c7.FEATS}
    (scores,) = c7.frame_scores(s_tr, s_te, te, [3], sigma=0)
    # Frame 0 holds two objects, so its score per feature is the larger one (0.8); frame 1 holds none.
    assert np.allclose(scores, [2.4, 0.0, 1.5])
