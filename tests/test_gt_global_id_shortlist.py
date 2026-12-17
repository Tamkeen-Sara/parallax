"""The global identity linking shortlist: a bounded, rank free pick of the best cross-clip pairs,
and the timetable narrowing note, on synthetic vectors and a tiny schedule. Never opens a crop."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("global_id_shortlist", Path(__file__).resolve().parents[1] / "scripts/gt/global_id_shortlist.py")
shortlist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shortlist)


def test_global_top_n_picks_the_highest_scores_from_the_whole_matrix():
    sim = np.array([[0.9, 0.1, 0.2], [0.1, 0.8, 0.1], [0.2, 0.1, 0.7]])
    pairs = shortlist.global_top_n(sim, 2)
    scores = sorted(sim[p] for p in pairs)
    assert scores == [0.8, 0.9]


def test_global_top_n_on_an_empty_matrix():
    assert shortlist.global_top_n(np.zeros((0, 0)), 5) == []


def test_percentile_rank_of_the_highest_score_is_near_the_top():
    sim = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    assert shortlist.percentile_rank(sim, 0.9) == 100.0
    assert shortlist.percentile_rank(sim, 0.1) == 20.0


def test_percentile_rank_on_an_empty_matrix_is_zero():
    assert shortlist.percentile_rank(np.zeros((0, 0)), 0.5) == 0.0


def test_cosine_matrix_normalises_before_the_dot_product():
    a = {"a1": np.array([3.0, 0.0])}
    b = {"b1": np.array([0.0, 5.0]), "b2": np.array([6.0, 0.0])}
    ka, kb, sim = shortlist.cosine_matrix(a, b)
    assert ka == ["a1"] and kb == ["b1", "b2"]
    assert sim[0, 0] == 0.0 and abs(sim[0, 1] - 1.0) < 1e-6


def test_timetable_note_flags_a_shared_section_as_plausible():
    rows = [
        {"item_id": "X1", "section": "2K26-BSCS-A", "course": "CS-110", "room": "CR1", "date": "2026-09-17"},
        {"item_id": "X2", "section": "2K26-BSCS-A", "course": "CS-110", "room": "CR2", "date": "2026-09-18"},
    ]
    label, note = shortlist.timetable_note(rows, "X1", "X2")
    assert "plausible" in note
    assert "X1" in label and "X2" in label


def test_timetable_note_flags_disjoint_sections_as_unexpected():
    rows = [
        {"item_id": "D001", "section": "2K26-BSCS-A", "course": "MATH-125", "room": "CR1", "date": "2026-09-17"},
        {"item_id": "D006", "section": "2K26-BSCS-B", "course": "CS-110", "room": "CR2", "date": "2026-09-18"},
    ]
    _, note = shortlist.timetable_note(rows, "D001", "D006")
    assert "no shared student cohort expected" in note


def test_timetable_note_with_a_missing_schedule_row_does_not_crash():
    label, note = shortlist.timetable_note([], "D001", "D006")
    assert "skipped" in note
