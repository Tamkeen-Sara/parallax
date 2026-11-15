"""Sampling plan for manual ground truth: coverage, reproducibility, and the footage guard."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from typer.testing import CliRunner

from parallax.cli.data_cmd import data_app
from parallax.core.timetable import load_timetable
from parallax.pipelines.data.sampling import build_plan, write_plan

KHI = ZoneInfo("Asia/Karachi")
TIMETABLE = """room,weekday,start,end,section,course_code
CR1,Mon,09:00,10:00,CS-15E,CS101
CR1,Tue,09:00,10:00,CS-15F,CS101
CR2,Mon,10:00,11:00,CS-15E,MT102
CR2,Wed,09:00,10:00,CS-15G,MT102
"""
ROOMS = "camera_id,room,kind\ncam1,CR1,classroom\ncam2,CR2,classroom\ncorr,Corridor,corridor\n"


@pytest.fixture()
def tt(tmp_path):
    (tmp_path / "t.csv").write_text(TIMETABLE)
    (tmp_path / "r.csv").write_text(ROOMS)
    return load_timetable(tmp_path / "t.csv", tmp_path / "r.csv")


def index_rows():
    """Two weeks, Monday to Friday, 9 to 17, one video per camera per day."""
    rows = []
    day = datetime(2026, 11, 16, 9, tzinfo=KHI)
    for d in range(12):
        t = day + timedelta(days=d)
        if t.weekday() > 4:
            continue
        for cam in ("cam1", "cam2", "corr"):
            rows.append({"video_id": f"{cam}-{t:%m%d}", "camera_code": cam, "status": "ok", "duration_s": 8 * 3600,
                         "corrected_start_time": t.isoformat(), "start_time": t.isoformat()})
    return rows


def key(plan):
    return [(w.window_id, w.camera_code, w.video_id, w.start_s, w.end_s) for w in plan.windows]


def test_same_seed_same_plan_and_a_different_seed_differs(tt):
    a = build_plan(tt, index_rows(), seed=1)
    assert key(a) == key(build_plan(tt, index_rows(), seed=1))
    assert key(a) != key(build_plan(tt, index_rows(), seed=2))


def test_tier_a_spreads_over_rooms_and_adds_the_corridor(tt):
    plan = build_plan(tt, index_rows(), a_sessions=4, b_budget_min=0)
    a = [w for w in plan.windows if w.tier == "A"]
    assert {w.room for w in a if w.reason == "whole class"} == {"CR1", "CR2"}
    sessions = {w.session_id for w in a}
    assert len(sessions) == 4
    assert any(w.camera_code == "corr" and w.reason == "around a class" for w in a), "the corridor around each class is labelled too"


def test_tier_b_respects_its_budget_and_never_overlaps_tier_a(tt):
    plan = build_plan(tt, index_rows(), a_sessions=3, b_budget_min=60, b_window_min=5)
    assert 55 <= plan.minutes("B") <= 60
    abs_a = [(w.camera_code, w.abs_start, w.abs_start + w.end_s - w.start_s) for w in plan.windows if w.tier == "A"]
    for w in (x for x in plan.windows if x.tier == "B"):
        s, e = w.abs_start, w.abs_start + w.end_s - w.start_s
        assert not any(c == w.camera_code and s < y and x < e for c, x, y in abs_a)
    assert {w.camera_code for w in plan.windows if w.tier == "B"} == {"cam1", "cam2", "corr"}, "every camera is sampled"


def test_tier_c_pairs_each_alarm_with_a_quiet_window(tt):
    start = datetime(2026, 11, 17, 11, tzinfo=KHI).timestamp()
    events = [{"camera_code": "cam1", "ts": str(start), "kind": "fall"}, {"camera_code": "corr", "ts": str(start + 7200), "kind": "crowd"}]
    plan = build_plan(tt, index_rows(), events=events, a_sessions=0, b_budget_min=0, c_normal_ratio=1.0)
    c = [w for w in plan.windows if w.tier == "C"]
    assert sum(w.reason.startswith("alarm") for w in c) == 2 and sum(w.reason.startswith("quiet") for w in c) == 2
    for q in (w for w in c if w.reason.startswith("quiet")):
        assert all(abs(q.abs_start - float(e["ts"])) > 60 for e in events if e["camera_code"] == q.camera_code)


def test_missing_cameras_and_footage_are_reported_not_hidden(tt):
    rows = [r for r in index_rows() if r["camera_code"] != "cam2"]
    plan = build_plan(tt, rows, a_sessions=6, b_budget_min=0)
    assert any("cam2" in n for n in plan.notes)
    assert any("tier A" in n for n in plan.notes) or len({w.session_id for w in plan.windows if w.tier == "A"}) <= 6


def test_windows_stay_inside_their_video(tt):
    plan = build_plan(tt, index_rows(), a_sessions=4, b_budget_min=60)
    for w in plan.windows:
        assert 0 <= w.start_s < w.end_s <= 8 * 3600 + 1


def test_cli_writes_a_csv_and_refuses_an_output_inside_the_footage_root(tt, tmp_path):
    idx = tmp_path / "footage_index.csv"
    rows = index_rows()
    with open(idx, "w", newline="", encoding="utf-8") as f:
        cols = ["video_id", "camera_code", "rel_path", "size_bytes", "duration_s", "start_time", "start_time_source",
                "time_status", "clock_offset_s", "corrected_start_time", "naming_style", "status", "error"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({**{c: "" for c in cols}, **r, "size_bytes": 1, "clock_offset_s": 0})
    args = ["sample", "--index", str(idx), "--timetable", str(tmp_path / "t.csv"), "--rooms", str(tmp_path / "r.csv"), "--b-minutes", "30"]
    ok = CliRunner().invoke(data_app, args + ["--out", str(tmp_path / "work" / "plan.csv")])
    assert ok.exit_code == 0, ok.output
    assert (tmp_path / "work" / "plan.csv").read_text().startswith("window_id,tier")
    root = tmp_path / "footage"
    root.mkdir()
    bad = CliRunner().invoke(data_app, args + ["--footage-root", str(root), "--out", str(root / "plan.csv")])
    assert bad.exit_code == 2 and not (root / "plan.csv").exists()
