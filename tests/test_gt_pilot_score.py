"""Pilot scoring against manual boxes: matching, identity counts, coverage levels and the CVAT reader, on synthetic data."""

import importlib.util
import zipfile
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("pilot", Path(__file__).resolve().parents[1] / "scripts/gt/pilot_score.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def _gt(frames: int = 4):
    a, b = np.array([0, 0, 10, 40.0]), np.array([50, 0, 60, 20.0])
    people = {"lA": {"visibility": "visible", "head_covering": "none"}, "lB": {"visibility": "partly_hidden", "head_covering": "hijab"}}
    return {"frames": {f: [("lA", a, people["lA"]), ("lB", b, people["lB"])] for f in range(frames)}, "people": people, "n_frames": frames, "size": (100, 100)}


def test_perfect_tracks_score_one_and_a_switch_is_counted():
    gt = _gt()
    a, b = gt["frames"][0][0][1], gt["frames"][0][1][1]
    perfect = {f: [(1, a, 0.9), (2, b, 0.9)] for f in range(4)}
    s = pilot.score_clip(gt, perfect)
    assert s["detection"]["precision"] == 1.0 and s["detection"]["recall"] == 1.0
    assert s["identity"]["idf1"] == 1.0 and s["identity"]["switches"] == 0
    # Person A changes tracker id halfway and one false box appears.
    switched = {f: [(1 if f < 2 else 3, a, 0.9), (2, b, 0.9)] + ([(9, np.array([80, 80, 90, 99.0]), 0.5)] if f == 0 else []) for f in range(4)}
    s = pilot.score_clip(gt, switched)
    assert s["identity"]["switches"] == 1 and s["identity"]["fragments"] == 1
    assert s["detection"]["false_positives"] == 1 and s["detection"]["recall"] == 1.0
    assert s["identity"]["idf1"] < 1.0


def test_back_row_is_the_smallest_third_and_missed_people_lower_its_recall():
    gt = _gt()
    a = gt["frames"][0][0][1]
    only_a = {f: [(1, a, 0.9)] for f in range(4)}
    s = pilot.score_clip(gt, only_a)
    # B is the smaller person, so B is the back row, and B was never found.
    assert s["detection"]["recall_by_row"]["back"]["recall"] == 0.0
    assert s["detection"]["recall_by_row"]["front and middle"]["recall"] == 1.0
    assert s["levels"]["partial"]["recall"] == 0.0 and s["levels"]["open"]["recall"] == 1.0


def test_coverage_levels():
    assert pilot.coverage_level({"face_covering": "full", "head_covering": "hijab"}) == "full"
    assert pilot.coverage_level({"face_covering": "none", "head_covering": "dupatta"}) == "partial"
    assert pilot.coverage_level({"face_covering": "none", "head_covering": "cap"}) == "open"


def test_cvat_reader_skips_outside_boxes_and_keys_people_by_local_id(tmp_path):
    xml = """<annotations><version>1.1</version><meta><task><size>2</size><original_size><width>100</width><height>80</height></original_size></task></meta>
<track id="0" label="person">
 <box frame="0" outside="0" xtl="1" ytl="2" xbr="11" ybr="32"><attribute name="local_id">7</attribute><attribute name="visibility">visible</attribute></box>
 <box frame="1" outside="1" xtl="1" ytl="2" xbr="11" ybr="32"><attribute name="local_id">7</attribute><attribute name="visibility">visible</attribute></box>
</track></annotations>"""
    z = tmp_path / "X.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("annotations.xml", xml)
    gt = pilot.read_cvat(z)
    assert gt["n_frames"] == 2 and gt["size"] == (100, 80)
    assert list(gt["frames"]) == [0] and gt["frames"][0][0][0] == "l7"
    assert gt["people"]["l7"]["visibility"] == "visible"
