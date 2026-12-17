"""CR2 cross-day shortlist: tracker ids averaged from a cache, scored the same rank-free way
as the D001/D006 shortlist. Never a reported identity count, only a lead for a person to check."""

import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("cr2_crossday", Path(__file__).resolve().parents[1] / "scripts/gt/cr2_crossday_shortlist.py")
cr2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr2)


def _cache(tmp_path, camera_id, track_vecs, name="cache.pkl"):
    """track_vecs: {track_id: [vec, vec, ...]} across several frames."""
    sessions = [[]]
    n_frames = max(len(vs) for vs in track_vecs.values())
    for f in range(n_frames):
        persons, embs = [], []
        for tid, vecs in track_vecs.items():
            if f < len(vecs):
                persons.append({"local_track_id": tid})
                embs.append(vecs[f])
        sessions[0].append({"camera_id": camera_id, "frame_idx": f, "persons": persons, "embs": np.asarray(embs, np.float32)})
    p = tmp_path / name
    with open(p, "wb") as fh:
        pickle.dump({"meta": {}, "sessions": sessions}, fh)
    return p


def test_track_embeddings_averages_each_tracks_own_vectors(tmp_path):
    p = _cache(tmp_path, "cr02", {1: [np.array([1.0, 0.0]), np.array([3.0, 0.0])], 2: [np.array([0.0, 2.0])]})
    out = cr2.track_embeddings(p, min_frames=1)
    assert set(out) == {"1", "2"}
    assert np.allclose(out["1"], [2.0, 0.0])
    assert np.allclose(out["2"], [0.0, 2.0])


def test_track_embeddings_filters_by_camera(tmp_path):
    p = _cache(tmp_path, "cr02", {1: [np.array([1.0, 0.0])]})
    assert cr2.track_embeddings(p, camera_id="cr05", min_frames=1) == {}
    assert len(cr2.track_embeddings(p, camera_id="cr02", min_frames=1)) == 1


def test_track_embeddings_drops_a_track_held_for_fewer_than_min_frames(tmp_path):
    p = _cache(tmp_path, "cr02", {
        "brief": [np.array([1.0, 0.0])],
        "held": [np.array([0.0, 1.0])] * 5,
    })
    out = cr2.track_embeddings(p, min_frames=3)
    assert set(out) == {"held"}


def test_main_writes_the_top_n_cross_day_pairs_labelled_not_measured(tmp_path, capsys):
    a = _cache(tmp_path, "cr02", {"a1": [np.array([1.0, 0.0])], "a2": [np.array([0.0, 1.0])]}, name="a.pkl")
    b = _cache(tmp_path, "cr02", {"b1": [np.array([1.0, 0.0])], "b2": [np.array([0.0, 1.0])]}, name="b.pkl")
    out = tmp_path / "queue.csv"
    rc = cr2.main(["--cache-a", str(a), "--cache-b", str(b), "--out", str(out), "--top-n", "1", "--min-frames", "1"])
    assert rc == 0
    rows = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 2  # header plus one row
    assert "not measured for accuracy" in rows[1]
    assert "a1" in rows[1] and "b1" in rows[1]
