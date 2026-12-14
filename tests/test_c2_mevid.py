"""The MEVID protocol of scripts/kaggle_c2_mevid.py on small hand made tracklets."""

import ast
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("c2_mevid", Path(__file__).resolve().parents[1] / "scripts" / "kaggle_c2_mevid.py")
c2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c2)


def unit(rows):
    a = np.array(rows, np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_same_camera_match_is_left_out():
    # The query's nearest tracklet is the same person on the same camera, which the protocol drops,
    # so the remaining true match on another camera sits at rank 2 behind a stranger.
    q = np.array([[1, 1, 10]])
    g = np.array([[1, 1, 10], [2, 1, 11], [1, 2, 12]])
    qf = unit([[1, 0]])
    gf = unit([[1, 0], [0.9, 0.1], [0.5, 0.5]])
    r = c2.evaluate(qf, gf, q, g)
    assert r["rank1"] == 0.0 and r["rank5"] == 1.0
    assert abs(r["mAP"] - 0.5) < 1e-9


def test_clothing_change_and_same_clothes_settings():
    q = np.array([[1, 1, 10]])
    g = np.array([[1, 1, 11], [1, 2, 12], [3, 1, 13]])
    qf = unit([[1, 0]])
    gf = unit([[1, 0], [0, 1], [0.7, 0.7]])
    assert c2.evaluate(qf, gf, q, g, "all")["rank1"] == 1.0
    cc = c2.evaluate(qf, gf, q, g, "cc")
    assert cc["rank1"] == 0.0 and cc["rank5"] == 1.0
    assert c2.evaluate(qf, gf, q, g, "sc")["mAP"] == 1.0


def test_query_without_true_match_is_not_counted():
    q = np.array([[1, 1, 10], [5, 1, 10]])
    g = np.array([[1, 1, 11]])
    r = c2.evaluate(unit([[1, 0], [1, 0]]), unit([[1, 0]]), q, g)
    assert r["queries"] == 1 and r["rank1"] == 1.0


def test_name_offset_detects_one_based_rows():
    names = ["0001O001C330T001F00000.jpg", "0001O001C330T001F00001.jpg", "0002O001C331T002F00000.jpg"]
    assert c2.name_offset(np.array([[0, 1, 1, 1, 330], [2, 2, 2, 1, 331]]), names) == 0
    assert c2.name_offset(np.array([[1, 2, 1, 1, 330], [3, 3, 2, 1, 331]]), names) == 1


def test_kernel_cell_is_valid_python():
    ast.parse(c2.notebook()["cells"][0]["source"])
