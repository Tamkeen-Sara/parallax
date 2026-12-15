"""The pure parts of the V-JEPA campus script: clip selection, normality scores and the gap report."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vjepa_campus", ROOT / "scripts" / "jepa" / "vjepa_campus.py")
vj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vj)


def _rows():
    rows = []
    for cam, room in (("F01", "CR1"), ("F02", "CR2"), ("F05", "CR5")):
        for day in ("2026-09-20", "2026-09-21", "2026-10-05"):
            rows.append({"video_id": f"{cam}-{day}", "camera": cam, "room": room, "date": day,
                         "usable_ranges": "[[0, 600]]", "rel_path": "x"})
    rows.append({"video_id": "F10-a", "camera": "F10", "room": "UG Corridor", "date": "2026-09-20",
                 "usable_ranges": "[[0, 600]]"})
    rows.append({"video_id": "F01-short", "camera": "F01", "room": "CR1", "date": "2026-09-20", "usable_ranges": "[[0, 1]]"})
    return rows


def test_select_assigns_roles_and_stays_inside_usable_ranges():
    clips = vj.select_clips(_rows(), ["CR1", "CR2"], "CR5", ("2026-09-17", "2026-09-30"), per_file=3, clip_s=3.6, seed=1)
    roles = {(c["camera"], c["date"]): c["role"] for c in clips}
    assert roles[("F01", "2026-09-20")] == "train"
    assert roles[("F01", "2026-09-21")] == "train_holdout"
    assert roles[("F01", "2026-10-05")] == "test_week"
    assert roles[("F05", "2026-09-20")] == "heldout_room"
    assert not any(c["room"] == "UG Corridor" for c in clips)
    assert not any(c["video_id"] == "F01-short" for c in clips)
    assert all(0 <= c["start_s"] <= 600 - 3.6 for c in clips)
    assert clips == vj.select_clips(_rows(), ["CR1", "CR2"], "CR5", ("2026-09-17", "2026-09-30"), 3, 3.6, 1)


def test_auc_and_knn_tell_a_shifted_room_apart():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, (60, 8))
    same = rng.normal(0, 1, (30, 8))
    shifted = rng.normal(0, 1, (30, 8)) + np.r_[4.0, np.zeros(7)]
    s_same, s_shift = vj.knn_scores(train, same, 5), vj.knn_scores(train, shifted, 5)
    assert vj.auc(s_same, s_shift) > 0.9
    assert abs(vj.auc(s_same, vj.knn_scores(train, rng.normal(0, 1, (30, 8)), 5)) - 0.5) < 0.2
    assert vj.auc(np.array([]), s_shift) is None


def test_gap_report_marks_cameras_with_too_few_clips():
    rng = np.random.default_rng(1)
    meta, feats = [], []
    for cam, room, n in (("F01", "CR1", 30), ("F02", "CR2", 30), ("F03", "CR3", 3)):
        for i in range(n):
            meta.append({"camera": cam, "room": room, "role": "train" if i % 5 else "train_holdout"})
            feats.append(rng.normal(0, 1, 8))
    for _ in range(20):
        meta.append({"camera": "F05", "room": "CR5", "role": "heldout_room"})
        feats.append(rng.normal(0, 1, 8) + 3)
    rep = vj.gap_report(np.array(feats), meta, ["CR1", "CR2", "CR3"], "CR5", k=5)
    assert rep["per_camera"]["F03"]["status"].startswith("insufficient")
    assert rep["heldout_room"]["clips"] == 20
    assert rep["heldout_room"]["auc_against_in_domain"] > 0.8
    assert set(rep["leave_one_room_out"]) >= {"CR1", "CR2"}


def test_output_inside_footage_is_refused(tmp_path):
    footage = tmp_path / "footage"
    footage.mkdir()
    inv = tmp_path / "files.csv"
    inv.write_text("video_id,camera,room,date,usable_ranges\n")
    with pytest.raises(Exception):
        vj.main(["select", "--footage", str(footage), "--inventory", str(inv), "--train-from", "2026-09-17",
                 "--train-to", "2026-09-30", "--out", str(footage / "out")])
    assert list(footage.iterdir()) == []
