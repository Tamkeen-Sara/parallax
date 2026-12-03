"""Task T7: a clip starts at exactly the scheduled second, keeps the frame rate, can span two files, and the
footage is never changed. The test video encodes the second of the day in its brightness, standing in for the clock."""

from __future__ import annotations

import json

import av
import numpy as np
import pytest

from parallax.core.footage import snapshot_tree
from parallax.pipelines.gt.clips import cut_schedule


def clock_video(path, first_second: int, seconds: int, fps: int = 5):
    """Every frame of second s has grey level (s % 200) + 30, with keyframes every 2 seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        st = out.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
        st.options = {"g": str(fps * 2), "sc_threshold": "0", "crf": "0"}
        for n in range(seconds * fps):
            s = first_second + n // fps
            img = np.full((48, 64, 3), (s % 200) + 30, np.uint8)
            for p in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(p)
        for p in st.encode():
            out.mux(p)


def level_of(second: int) -> int:
    return (second % 200) + 30


def first_and_last(path):
    with av.open(str(path)) as c:
        frames = [f.to_ndarray(format="rgb24").mean() for f in c.decode(c.streams.video[0])]
        rate = float(c.streams.video[0].average_rate)
    return frames[0], frames[-1], len(frames), rate


@pytest.fixture()
def setup(tmp_path):
    root = tmp_path / "footage"
    clock_video(root / "a" / "one.mp4", 0, 60)
    clock_video(root / "a" / "two.mp4", 60, 60)
    inventory = [{"camera": "F01", "video_id": "v1", "rel_path": "a/one.mp4", "start_iso": "2026-09-17T09:00:00+05:00", "duration_s": "60", "class": "clean"},
                 {"camera": "F01", "video_id": "v2", "rel_path": "a/two.mp4", "start_iso": "2026-09-17T09:01:00+05:00", "duration_s": "60", "class": "clean"}]
    item = lambda i, kind, start, end, **extra: {"item_id": i, "type": kind, "camera": "F01", "date": "2026-09-17", "start": start, "end": end, "double_of": "", **extra}  # noqa: E731
    schedule = [item("D001", "dense", "09:00:07", "09:00:37"), item("D002", "dense", "09:00:45", "09:01:15"),
                item("D003", "dense", "09:01:23", "09:01:53"), item("X001", "double", "09:00:07", "09:00:37", double_of="D001"),
                item("S001", "session", "09:00:00", "09:02:00")]
    return root, inventory, schedule, tmp_path / "clips"


def test_three_clips_start_at_the_scheduled_second_and_span_files(setup):
    root, inventory, schedule, out = setup
    before = snapshot_tree(root)
    report = cut_schedule(schedule, inventory, root, out, progress=lambda m: None)
    assert report["unchanged"] and snapshot_tree(root) == before
    assert report["failed"] == [] and set(report["cut"]) == {"D001", "D002", "D003", "X001"} and report["skipped"] == ["S001"]
    for iid, second in (("D001", 7), ("D002", 45), ("D003", 83)):
        first, last, n, rate = first_and_last(out / f"{iid}.mp4")
        assert first == pytest.approx(level_of(second), abs=3), iid
        assert last == pytest.approx(level_of(second + 29), abs=3), iid
        assert n == 150 and rate == pytest.approx(5)
    meta = json.loads((out / "D002.json").read_text())
    assert [s["video_id"] for s in meta["sources"]] == ["v1", "v2"] and meta["on_screen_start"] == "09:00:45"
    assert meta["sources"][0]["offset_s"] == 45 and meta["duration_s"] == 30
    assert (out / "X001.mp4").read_bytes() == (out / "D001.mp4").read_bytes()
    session = json.loads((out / "S001.json").read_text())
    assert len(session["sources"]) == 2 and not (out / "S001.mp4").exists()


def test_clips_may_not_be_written_into_the_footage(setup):
    from parallax.core.footage import FootageWriteRefused

    root, inventory, schedule, _ = setup
    with pytest.raises(FootageWriteRefused):
        cut_schedule(schedule, inventory, root, root / "clips", progress=lambda m: None)
