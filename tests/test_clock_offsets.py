"""Per-camera clock offsets: corrected time reorders sightings across cameras."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import yaml

from parallax.core.sitetime import to_ts
from parallax.core.config import load_settings
from parallax.core.schemas import Camera
from parallax.pipelines.data.footage_index import build_footage_index, read_index
from parallax.perception.video import Feed, merged_feeds
from tests.test_footage_index import tiny_video


def two_cameras(tmp_path: Path) -> tuple[Path, Path]:
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    tiny_video(a, seconds=1.0)
    tiny_video(b, seconds=1.0)
    return a, b


def first_sightings(cams: list[Camera]) -> list[tuple[str, float]]:
    feeds = [Feed(c, sample_fps=5.0) for c in cams]
    seen: dict[str, float] = {}
    for fr in merged_feeds(feeds):
        seen.setdefault(fr.camera_id, fr.ts)
    for f in feeds:
        f.close()
    return sorted(seen.items(), key=lambda kv: kv[1])


def test_forty_second_offset_reorders_two_sightings(tmp_path):
    a, b = two_cameras(tmp_path)
    # On the recorders' own clocks, F02 saw the person 20 seconds before F01 did.
    f01 = dict(camera_id="F01", name="Corridor", source=str(a), start_time=datetime(2026, 9, 17, 9, 0, 30))
    f02 = dict(camera_id="F02", name="Gate", source=str(b), start_time=datetime(2026, 9, 17, 9, 0, 10))
    raw = first_sightings([Camera(**f01), Camera(**f02)])
    assert [c for c, _ in raw] == ["F02", "F01"]
    # F02's clock runs 40 seconds behind, so its true time is 40 seconds later and F01 came first.
    fixed = first_sightings([Camera(**f01), Camera(**f02, clock_offset_s=40.0)])
    assert [c for c, _ in fixed] == ["F01", "F02"]
    assert fixed[1][1] - fixed[0][1] == 20.0


def test_frames_keep_recorder_time_for_the_cache(tmp_path):
    a, _ = two_cameras(tmp_path)
    cam = Camera(camera_id="F01", name="x", source=str(a), start_time=datetime(2026, 9, 17, 9), clock_offset_s=40.0)
    feed = Feed(cam, sample_fps=5.0)
    fr = feed.read()
    feed.close()
    assert fr.ts - fr.recorded_ts == 40.0
    assert fr.recorded_ts == to_ts(datetime(2026, 9, 17, 9)) + fr.frame_idx / fr.source_fps


def test_site_file_applies_the_offsets_file(tmp_path):
    a, b = two_cameras(tmp_path)
    offsets = tmp_path / "offsets.yaml"
    offsets.write_text(yaml.safe_dump({"offsets": {"F01": -5, "F02": 40}}))
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({
        "site": "t", "clock_offsets_file": str(offsets),
        "cameras": [{"camera_id": "F01", "name": "a", "source": str(a)},
                    {"camera_id": "F02", "name": "b", "source": str(b), "clock_offset_s": 3}],
    }))
    s = load_settings(site)
    assert {c.camera_id: c.clock_offset_s for c in s.cameras} == {"F01": -5.0, "F02": 3.0}


def test_index_writes_offsets_and_corrected_start(tmp_path):
    root = tmp_path / "footage"
    tiny_video(root / "cam a" / "17-09-2026" / "CH01_20260917090010.mp4")
    tiny_video(root / "cam b" / "17-09-2026" / "CH02_20260917090030.mp4")
    build_footage_index(root, tmp_path / "work", clock_offsets={"F01": 40.0})
    rows = {r["camera_code"]: r for r in read_index(tmp_path / "work")}
    assert rows["F01"]["clock_offset_s"] == 40.0
    assert rows["F01"]["corrected_start_time"].endswith("09:00:50+05:00")
    assert rows["F02"]["corrected_start_time"] == rows["F02"]["start_time"]
    # Ordered by corrected time, F02 (09:00:30) now comes before F01 (09:00:50).
    order = sorted(rows.values(), key=lambda r: r["corrected_start_time"])
    assert [r["camera_code"] for r in order] == ["F02", "F01"]
