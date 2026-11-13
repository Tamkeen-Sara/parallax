"""parallax campus run: windows, resume, disk and footage checks. The labelling itself is replaced by a stub."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from parallax.cli.main import app
from parallax.core.footage import FootageWriteRefused
from parallax.pipelines.annotation.auto import AutoError
from parallax.pipelines.campus_run import CampusRunError, check_plan, make_plan, run_campus, split_windows, timing_table


@pytest.fixture()
def video(tmp_path: Path) -> Path:
    p = tmp_path / "footage" / "cam.mp4"
    p.parent.mkdir()
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(10 * 65):  # 65 seconds
        w.write(np.full((48, 64, 3), i % 255, np.uint8))
    w.release()
    return p


@pytest.fixture()
def site(tmp_path: Path) -> Path:
    p = tmp_path / "base.yaml"
    p.write_text(yaml.safe_dump({"site": "unit", "perception": {"detector": "rfdetr", "sample_fps": 1}}), encoding="utf-8")
    return p


def stub(calls: list):
    def runner(opts):
        calls.append((opts.start_s, opts.end_s))
        return {"seconds": 3.0, "frames_processed": int((opts.end_s - opts.start_s) * opts.sample_fps),
                "stages": [{"stage": "perception", "seconds": 2.0}, {"stage": "export", "seconds": 0.5}], "counts": {"anomaly": 1}}
    return runner


def test_windows_cover_the_video_without_gaps():
    assert split_windows(65, 30) == [(0, 30), (30, 60), (60, 65)]
    assert split_windows(65, 30, start_s=10, end_s=50) == [(10, 40), (40, 50)]
    with pytest.raises(CampusRunError):
        split_windows(65, 30, start_s=70)


def test_the_plan_reports_frames_disk_and_no_estimate_before_a_rate_exists(video, site, tmp_path):
    plan = make_plan(str(video), "cr01", str(site), tmp_path / "out", 30, None, free_mb=10_000)
    assert plan.frames == 65 and len(plan.windows) == 3 and plan.estimate_s is None
    assert any("measured on the first window" in line for line in plan.lines())


def test_not_enough_disk_stops_before_any_work(video, site, tmp_path):
    plan = make_plan(str(video), "cr01", str(site), tmp_path / "out", 30, None, free_mb=0.001)
    with pytest.raises(CampusRunError, match="not enough disk"):
        check_plan(plan, tmp_path / "out")


def test_an_output_folder_inside_the_footage_folder_is_refused(video, site):
    plan = make_plan(str(video), "cr01", str(site), video.parent / "out", 30, None, free_mb=10_000)
    with pytest.raises(FootageWriteRefused):
        check_plan(plan, video.parent / "out")


def test_a_stopped_run_continues_from_the_first_unfinished_window(video, site, tmp_path):
    out, calls = tmp_path / "out", []
    boom = {"n": 0}

    def flaky(opts):
        boom["n"] += 1
        if boom["n"] == 2:
            raise AutoError("model server went away")
        return stub(calls)(opts)

    with pytest.raises(CampusRunError, match="w001 stopped"):
        run_campus(str(video), out, str(site), window_s=30, sample_fps=1, say=lambda s: None, runner=flaky)
    assert calls == [(0, 30)]
    state = run_campus(str(video), out, str(site), window_s=30, sample_fps=1, say=lambda s: None, runner=stub(calls))
    assert calls == [(0, 30), (30, 60), (60, 65)]  # window 0 was not run again
    assert state["finished"] and set(state["done"]) == {"w000", "w001", "w002"}


def test_the_measured_rate_is_written_and_used_for_the_next_estimate(video, site, tmp_path):
    out = tmp_path / "out"
    run_campus(str(video), out, str(site), window_s=30, sample_fps=1, say=lambda s: None, runner=stub([]))
    rates = json.loads((out / "rates.json").read_text(encoding="utf-8"))
    assert rates["seconds_per_frame"] > 0
    again = make_plan(str(video), "cr01", str(site), out, 30, 1, free_mb=10_000)
    assert again.estimate_s is not None


def test_changing_the_settings_starts_a_fresh_run(video, site, tmp_path):
    out, calls = tmp_path / "out", []
    run_campus(str(video), out, str(site), window_s=30, sample_fps=1, say=lambda s: None, runner=stub(calls))
    run_campus(str(video), out, str(site), window_s=60, sample_fps=1, say=lambda s: None, runner=stub(calls))
    assert calls[-2:] == [(0, 60), (60, 65)]


def test_the_timing_table_has_a_row_per_window(video, site, tmp_path):
    state = run_campus(str(video), tmp_path / "out", str(site), window_s=30, sample_fps=1, say=lambda s: None, runner=stub([]))
    rows = timing_table(state)
    assert len(rows) == 4 and "perception" in rows[0]


def test_the_cli_plan_only_prints_the_plan(video, site, tmp_path):
    r = CliRunner().invoke(app, ["campus", "run", "--video", str(video), "--out", str(tmp_path / "o"), "--site", str(site),
                                 "--window-minutes", "0.5", "--sample-fps", "1", "--plan-only"])
    assert r.exit_code == 0, r.output
    assert "3 windows" in r.output
