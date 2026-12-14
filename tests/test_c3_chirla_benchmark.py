"""The C3 script must score CHIRLA the way the CHIRLA repository does, or our row is not comparable."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("c3", Path(__file__).resolve().parents[1] / "scripts" / "c3_chirla_benchmark.py")
c3 = importlib.util.module_from_spec(_spec)
sys.modules["c3"] = c3  # a dataclass looks its module up while it is being defined
_spec.loader.exec_module(c3)


def _crop(split, k, pid, scenario="long_term"):
    return c3.Crop(f"{split}_{k}_{pid}", scenario, split, f"{split}_{k}", k, "seq_000", "camera_1", pid)


def test_path_fields_are_read_including_unknown_people():
    c = c3.parse_path("benchmark/reid/multi_camera_long_term/test/test_3/seq_004/imgs/camera_2_2023-06-08-12:29:08/-5/frame_12.png")
    assert (c.scenario, c.split, c.subset, c.k, c.seq, c.pid) == ("multi_camera_long_term", "test", "test_3", 3, "seq_004", -5)
    assert c3.parse_path("benchmark/reid/long_term/test/test_0/seq_000/camera_1.json") is None


def test_subset_zero_never_enters_the_reported_number():
    assert not c3.reported(_crop("test", 0, 1)) and not c3.reported(_crop("train", 0, 1))
    assert c3.reported(_crop("test", 1, 1))


def test_closed_set_drops_unknown_and_absent_queries_but_keeps_the_whole_gallery():
    g_ids = np.array([1, 2, -3])
    g = np.eye(3, dtype=np.float32)
    q_ids = np.array([1, -3, 7, 2])
    q = np.array([[0, 0, 1], [0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float32)
    r = c3.evaluate_pair(q, q_ids, g, g_ids)
    # Query 1 is closest to the unknown gallery item, which stays in the ranking, so it misses at rank 1.
    assert r["queries"] == 2 and r["dropped_queries"] == 2 and r["gallery"] == 3
    assert r["rank1"] == pytest.approx(0.5)
    assert r["mAP"] == pytest.approx((0.5 + 1.0) / 2)  # query 1 finds its match at rank 2, after the tie keeps gallery order


def test_subsets_are_paired_by_index_and_averaged_with_equal_weight():
    crops = [_crop("train", 1, 1), _crop("train", 1, 2), _crop("test", 1, 1),
             _crop("train", 2, 1), _crop("train", 2, 2), _crop("test", 2, 1), _crop("test", 2, 1), _crop("test", 2, 1),
             _crop("train", 0, 1), _crop("test", 0, 2)]
    e = np.array([[1, 0], [0, 1], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [1, 0], [1, 0]], np.float32)
    r = c3.evaluate_scenario(crops, e)
    assert set(r["subsets"]) == {"test_1", "test_2"}
    assert r["subsets"]["test_1"]["rank1"] == 1.0 and r["subsets"]["test_2"]["rank1"] == 0.0
    assert r["rank1"] == pytest.approx(0.5)  # equal weight per subset, not per query


def test_a_subset_with_only_unknown_queries_is_left_out():
    assert c3.evaluate_pair(np.ones((2, 2), np.float32), np.array([-1, -2]), np.ones((1, 2), np.float32), np.array([1])) is None
