"""The footage index on a mock tree with all three recorder naming styles, read only throughout."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from parallax.cli.data_cmd import data_app
from parallax.core.footage import FootageGuard, FootageWriteRefused, compare_snapshots, snapshot_tree
from parallax.pipelines.data.footage_index import build_footage_index, read_index, resolve_bare_names, resolve_passthrough_tops

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ROOT / "configs" / "sites" / "campus_cameras.yaml"


def tiny_video(path: Path, seconds: float = 2.0, fps: float = 5.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 24))
    for i in range(int(seconds * fps)):
        w.write(np.full((24, 32, 3), (i * 20) % 255, np.uint8))
    w.release()


@pytest.fixture()
def mock_tree(tmp_path: Path) -> Path:
    """Three recorders: stamped names, digit-only timestamps, and digit-only counters."""
    root = tmp_path / "footage"
    # Recorder A (camera folder "cam a"): label_start_end stamps.
    tiny_video(root / "cam a" / "17-09-2026" / "CH01_20260917083000_20260917083002.mp4")
    tiny_video(root / "cam a" / "17-09-2026" / "CH01_20260917090000.mp4")
    # Recorder B (camera folder "cam b"): 14 digit names that are day-first timestamps.
    tiny_video(root / "cam b" / "18-09-2026" / "18092026101500.mp4")
    tiny_video(root / "cam b" / "18-09-2026" / "18092026104500.mp4")
    # Recorder C (camera folder "cam c"): 14 digit counters, not times.
    tiny_video(root / "cam c" / "2026-09-19" / "00000000000123.mp4")
    tiny_video(root / "cam c" / "2026-09-19" / "00000000000124.mp4")
    tiny_video(root / "cam c" / "2026-09-19" / "00000000000125.mp4")
    # Things the index must skip or flag.
    (root / "cam a" / "Player").mkdir(parents=True)
    tiny_video(root / "cam a" / "Player" / "ignored_20260917083000.mp4")
    (root / "cam a" / "17-09-2026" / "notes.txt").write_text("not a video")
    (root / "cam b" / "18-09-2026" / "18092026110000.mp4").write_bytes(b"broken header")
    return root


def by_name(rows):
    return {Path(r["rel_path"]).name: r for r in rows}


def test_three_naming_styles_index_correctly(mock_tree, tmp_path):
    work = tmp_path / "work"
    resolver = tmp_path / "resolver.csv"
    with open(resolver, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder_code", "date_folder", "digits", "start_time", "start_time_source"])
        w.writerow(["F03", "2026-09-19", "00000000000123", "2026-09-19T08:00:00+05:00", "creation_tag"])
        w.writerow(["F03", "2026-09-19", "00000000000124", "2026-09-19T08:30:00+05:00", "manual"])
    summary = build_footage_index(mock_tree, work, cameras=CAMERAS, resolver=resolver)
    rows = by_name(read_index(work))

    assert len(rows) == 8 and "ignored_20260917083000.mp4" not in rows
    a = rows["CH01_20260917083000_20260917083002.mp4"]
    assert (a["camera_code"], a["naming_style"], a["start_time"], a["start_time_source"]) == \
        ("F01", "stamped", "2026-09-17T08:30:00+05:00", "file_name")
    assert a["status"] == "ok" and abs(a["duration_s"] - 2.0) < 0.5
    b = rows["18092026101500.mp4"]
    assert (b["camera_code"], b["naming_style"], b["start_time"]) == ("F02", "digits_timestamp", "2026-09-18T10:15:00+05:00")
    assert rows["18092026110000.mp4"]["status"] == "unreadable"
    c = [rows[f"00000000000{n}.mp4"] for n in (123, 124, 125)]
    assert all(r["naming_style"] == "digits_counter" and r["camera_code"] == "F03" for r in c)
    assert [r["start_time_source"] for r in c] == ["creation_tag", "manual", None]
    assert [r["time_status"] for r in c] == ["resolved", "resolved", "unresolved"]
    assert summary["counts"]["time_status"] == {"resolved": 7, "unresolved": 1}
    assert summary["integrity"]["unchanged"] is True
    assert summary["cameras"]["F01"]["location"] == "Classroom camera 1"


def test_a_pass_through_export_folder_is_re_homed_to_its_real_cameras(mock_tree, tmp_path):
    """A recorder export sometimes adds a whole extra top folder for one date range, holding its
    own copy of each camera's subfolder, instead of filing it inside each camera's own folder
    (seen on the real SEECS share: a week's export sat beside "cam a" and "cam b" rather than
    inside them). Natural order would otherwise give it a camera code of its own and shift every
    camera after it; its files must be attributed to the real camera folder they belong to."""
    tiny_video(mock_tree / "november export" / "cam a" / "CH01_20261123083000.mp4")
    tiny_video(mock_tree / "november export" / "cam b" / "CH02_20261123091500.mp4")
    work = tmp_path / "work"
    resolver = tmp_path / "resolver.csv"
    with open(resolver, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder_code", "date_folder", "digits", "start_time", "start_time_source"])
        w.writerow(["F03", "2026-09-19", "00000000000123", "2026-09-19T08:00:00+05:00", "creation_tag"])
        w.writerow(["F03", "2026-09-19", "00000000000124", "2026-09-19T08:30:00+05:00", "manual"])
    build_footage_index(mock_tree, work, cameras=CAMERAS, resolver=resolver)
    rows = by_name(read_index(work))
    # cam a and cam b keep the same codes as before the export folder was added (F01, F02), and
    # the export folder itself never becomes a camera (there is no F04).
    assert rows["CH01_20260917083000_20260917083002.mp4"]["camera_code"] == "F01"
    assert rows["18092026101500.mp4"]["camera_code"] == "F02"
    assert rows["CH01_20261123083000.mp4"]["camera_code"] == "F01"
    assert rows["CH02_20261123091500.mp4"]["camera_code"] == "F02"
    assert {r["camera_code"] for r in rows.values()} == {"F01", "F02", "F03"}


def test_a_passthrough_child_with_a_different_name_only_merges_when_aliased():
    """A mismatch is never guessed into a merge: it keeps its own folder code until a person
    names the pair in ``passthrough_aliases``."""
    files = [
        {"rel": "cam a/17-09-2026/f1.mp4", "top": "cam a"},
        {"rel": "cam b/17-09-2026/f2.mp4", "top": "cam b"},
        {"rel": "november export/cam a/f3.mp4", "top": "november export"},
        {"rel": "november export/cam b renamed/f4.mp4", "top": "november export"},
    ]
    resolve_passthrough_tops(files)
    assert {f["top"] for f in files} == {"cam a", "cam b", "november export"}
    assert next(f for f in files if f["rel"].endswith("f3.mp4"))["top"] == "cam a"
    assert next(f for f in files if f["rel"].endswith("f4.mp4"))["top"] == "november export"

    resolve_passthrough_tops(files, aliases={"cam b renamed": "cam b"})
    assert next(f for f in files if f["rel"].endswith("f4.mp4"))["top"] == "cam b"


def test_output_inside_root_is_refused(mock_tree):
    before = snapshot_tree(mock_tree)
    for bad in (mock_tree, mock_tree / "index", mock_tree / "cam a" / "deep" / "out"):
        with pytest.raises(FootageWriteRefused, match="read only"):
            build_footage_index(mock_tree, bad, cameras=CAMERAS)
    assert snapshot_tree(mock_tree) == before
    res = CliRunner().invoke(data_app, ["index", str(mock_tree), "--out", str(mock_tree / "x"), "--cameras", str(CAMERAS)])
    assert res.exit_code == 2 and "read only" in res.output
    assert not (mock_tree / "x").exists()


def test_snapshot_reports_no_change_and_detects_change(mock_tree, tmp_path):
    res = CliRunner().invoke(data_app, ["index", str(mock_tree), "--out", str(tmp_path / "w"), "--cameras", str(CAMERAS)])
    assert res.exit_code == 0, res.output
    assert "footage folder unchanged" in res.output
    assert "No file in the footage folder was added, removed or modified." in (tmp_path / "w" / "integrity.txt").read_text()
    before = snapshot_tree(mock_tree)
    target = mock_tree / "cam a" / "17-09-2026" / "notes.txt"
    target.write_text("changed by another program")
    os.utime(target, ns=(before["cam a/17-09-2026/notes.txt"][1] + 10**9,) * 2)
    report = compare_snapshots(before, snapshot_tree(mock_tree))
    assert report.changed == ["cam a/17-09-2026/notes.txt"] and not report.unchanged


def test_guard_refuses_deletes_under_root_and_reads_env(tmp_path, monkeypatch):
    root = tmp_path / "footage"
    root.mkdir()
    monkeypatch.setenv("PARALLAX_FOOTAGE_ROOTS", str(root))
    guard = FootageGuard.for_roots()
    with pytest.raises(FootageWriteRefused, match="work area only"):
        guard.check_delete(root / "cam a" / "x.mp4")
    guard.check_delete(tmp_path / "work" / "old_proxy.mp4")
    guard.check_output(tmp_path / "footage_index")  # a sibling with a similar name is not inside


def test_resolve_bare_names_from_inspection(tmp_path):
    bare = tmp_path / "bare_names.csv"
    with open(bare, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder_code", "date_folder", "digits", "duration_s", "creation_time_utc"])
        w.writerow(["F01", "2026-09-17", "00000000000002", "1800.00", ""])
        w.writerow(["F01", "2026-09-17", "00000000000001", "1800.00", "2026-09-17T03:00:00+00:00"])
        w.writerow(["F01", "2026-09-17", "00000000000009", "", ""])
        w.writerow(["F02", "2026-09-17", "00000000000005", "600", ""])
    counts = resolve_bare_names(bare, tmp_path / "resolver.csv", "+05:00")
    assert counts == {"creation_tag": 1, "order": 2, "unresolved": 1}
    rows = {r["digits"]: r for r in csv.DictReader(open(tmp_path / "resolver.csv", newline=""))}
    assert rows["00000000000001"]["start_time"] == "2026-09-17T08:00:00+05:00"
    assert rows["00000000000002"]["start_time"] == "2026-09-17T08:30:00+05:00"
    assert rows["00000000000002"]["start_time_source"] == "order"
    assert rows["00000000000005"]["start_time"] == ""
