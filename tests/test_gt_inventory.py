"""Task T3: frozen and black footage is classed correctly, ranges are right, and the footage folder is never touched."""

from __future__ import annotations

import pytest

from parallax.core.footage import FootageWriteRefused, snapshot_tree
from parallax.pipelines.gt.common import ranges_from_text, read_csv
from parallax.pipelines.gt.inventory import build_inventory
from tests.gt_video import make_video


@pytest.fixture(scope="module")
def footage(tmp_path_factory):
    root = tmp_path_factory.mktemp("footage")
    make_video(root / "cam_a" / "A_20260917090000_20260917090300_1.mp4", [("live", 180)])
    make_video(root / "cam_b" / "B_20260917090000_20260917090300_1.mp4", [("frozen", 180)])
    make_video(root / "cam_c" / "C_20260917090000_20260917090300_1.mp4", [("live", 40), ("frozen", 90), ("live", 50)])
    make_video(root / "cam_d" / "D_20260917090000_20260917090200_1.mp4", [("black", 120)])
    (root / "cam_e").mkdir()
    (root / "cam_e" / "E_20260917090000_20260917090100_1.mp4").write_bytes(b"this is not a video" * 50)
    return root


def run(footage, tmp_path, sample_seconds=0.0):
    summary = build_inventory(footage, tmp_path / "inv", rooms_csv=tmp_path / "none.csv", workers=1, sample_seconds=sample_seconds, progress=lambda m: None)
    return summary, {r["camera"]: r for r in read_csv(tmp_path / "inv" / "files.csv")}


def test_classes_and_usable_ranges(footage, tmp_path):
    before = snapshot_tree(footage)
    summary, rows = run(footage, tmp_path)
    assert snapshot_tree(footage) == before and summary["unchanged"], "the footage folder must not change"
    assert rows["F01"]["class"] == "clean" and rows["F01"]["decodable"] == "yes"
    assert ranges_from_text(rows["F01"]["usable_ranges"])[0][1] == pytest.approx(180, abs=1)
    assert rows["F02"]["class"] == "unusable" and float(rows["F02"]["frozen_fraction"]) > 0.95
    assert rows["F03"]["class"] == "partially_usable"
    ranges = ranges_from_text(rows["F03"]["usable_ranges"])
    assert len(ranges) == 2 and ranges[0][1] == pytest.approx(40, abs=3) and ranges[1][0] == pytest.approx(130, abs=3)
    assert rows["F04"]["class"] == "unusable" and float(rows["F04"]["black_fraction"]) > 0.95
    assert rows["F05"]["class"] == "unusable" and rows["F05"]["decodable"] == "no"
    assert rows["F01"]["start"] == "09:00:00" and rows["F01"]["end"] == "09:03:00" and rows["F01"]["date"] == "2026-09-17"
    assert float(rows["F01"]["frame_rate"]) == pytest.approx(5)


def test_sampled_scan_gives_the_same_classes(footage, tmp_path):
    _, rows = run(footage, tmp_path, sample_seconds=10)
    assert [rows[c]["class"] for c in ("F01", "F02", "F03", "F04", "F05")] == ["clean", "unusable", "partially_usable", "unusable", "unusable"]
    ranges = ranges_from_text(rows["F03"]["usable_ranges"])
    assert ranges[0][1] == pytest.approx(40, abs=11) and ranges[1][0] == pytest.approx(130, abs=11)


def test_coverage_counts_only_usable_minutes(footage, tmp_path):
    run(footage, tmp_path)
    cov = {r["camera"]: float(r["usable_minutes"]) for r in read_csv(tmp_path / "inv" / "coverage.csv")}
    assert cov["F01"] == pytest.approx(3.0, abs=0.1) and cov["F03"] == pytest.approx(1.5, abs=0.2)
    assert "F02" not in cov and "F04" not in cov


def test_output_inside_the_footage_folder_is_refused(footage):
    with pytest.raises(FootageWriteRefused):
        build_inventory(footage, footage / "inv", workers=1, progress=lambda m: None)
    assert not (footage / "inv").exists()
