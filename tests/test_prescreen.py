"""The pre-screen (plan Task 2.1): read only, resumable, numbers only."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from parallax.cli.data_cmd import data_app
from parallax.core.footage import FootageWriteRefused, snapshot_tree
from parallax.pipelines.data.footage_index import build_footage_index
from parallax.pipelines.data.prescreen import run_prescreen
from tests.test_data_pipeline import make_video
from tests.test_footage_index import CAMERAS, mock_tree  # noqa: F401  (fixture)


@pytest.fixture()
def indexed(mock_tree, tmp_path):
    # One clearly busy video next to the tiny ones, so motion has something to see.
    make_video(mock_tree / "cam a" / "17-09-2026" / "CH01_20260917100000.mp4", n_frames=60, speed=5)
    work = tmp_path / "work"
    build_footage_index(mock_tree, work / "index", cameras=CAMERAS)
    return mock_tree, work


def test_resumes_without_redoing_finished_videos(indexed):
    root, work = indexed
    before = snapshot_tree(root)
    first = run_prescreen(work / "index", root, work, {"detector": "none"}, max_videos=2)
    assert first["screened_now"] == 2 and first["remaining"] > 0
    done = {p.name: p.stat().st_mtime_ns for p in (work / "prescreen").glob("*.json")}
    second = run_prescreen(work / "index", root, work, {"detector": "none"})
    assert second["skipped_finished"] == 2 and second["remaining"] == 0
    assert all((work / "prescreen" / n).stat().st_mtime_ns == m for n, m in done.items()), "finished videos were recomputed"
    assert second["integrity"]["unchanged"] and snapshot_tree(root) == before
    # Changing a setting redoes the work, because the old numbers no longer match.
    third = run_prescreen(work / "index", root, work, {"detector": "none", "bucket_seconds": 30})
    assert third["skipped_finished"] == 0


def test_writes_numbers_only_and_scores_motion(indexed):
    root, work = indexed
    s = run_prescreen(work / "index", root, work, {"detector": "motion", "bucket_seconds": 1, "detect_every_s": 1})
    files = list((work / "prescreen").glob("*"))
    assert files and all(p.suffix == ".json" for p in files), "no frame or crop may be written"
    busy = [json.loads(p.read_text()) for p in files if json.loads(p.read_text())["series"]]
    assert busy and max(d["activity_score"] for d in busy) > 0
    assert "F01" in s["per_camera_hour"]


def test_refuses_output_inside_the_footage(indexed):
    root, work = indexed
    with pytest.raises(FootageWriteRefused):
        run_prescreen(work / "index", root, root / "screen", {"detector": "none"})
    res = CliRunner().invoke(data_app, ["prescreen", str(root), "--index", str(work / "index"), "--out", str(root / "x"),
                                        "--detector", "none"])
    assert res.exit_code == 2 and not (root / "x").exists()
