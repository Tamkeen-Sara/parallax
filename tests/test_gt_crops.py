"""Task T8: the right frames are chosen per local id and the crops cut the right pixels."""

from __future__ import annotations

import av
import cv2
import numpy as np
import pytest

from parallax.pipelines.gt.common import read_csv
from parallax.pipelines.gt.crops import export_crops, parse_export

FPS, FRAMES = 5, 150


def make_clip(path):
    """A grey scene with P1 as a red square and P2 as a blue square at fixed places."""
    with av.open(str(path), "w") as out:
        st = out.add_stream("libx264", rate=FPS)
        st.width, st.height, st.pix_fmt = 320, 180, "yuv420p"
        st.options = {"crf": "10"}
        for n in range(FRAMES):
            img = np.full((180, 320, 3), 100, np.uint8)
            img[40:140, 20:80] = (220, 30, 30)    # rgb red
            img[40:140, 200:260] = (30, 30, 220)  # rgb blue
            for p in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(p)
        for p in st.encode():
            out.mux(p)
    return path


def box(frame, x1, x2, vis, keyframe=0, outside=0, local="P1"):
    return (f'<box frame="{frame}" outside="{outside}" keyframe="{keyframe}" xtl="{x1}" ytl="40" xbr="{x2}" ybr="140" occluded="0">'
            f'<attribute name="visibility">{vis}</attribute><attribute name="local_id">{local}</attribute></box>')


def export_xml():
    # P1: mostly hidden early, visible between frames 50 and 100 with keyframes every 10, outside after 140.
    p1 = "".join(box(f, 20, 80, "visible" if 50 <= f <= 100 else "mostly_hidden", keyframe=int(f % 10 == 0), outside=int(f > 140)) for f in range(FRAMES))
    p2 = "".join(box(f, 200, 260, "partly_hidden", keyframe=int(f % 25 == 0), local="p2") for f in range(FRAMES))
    unnamed = '<track id="2" label="person"><box frame="0" outside="0" keyframe="1" xtl="1" ytl="1" xbr="9" ybr="9"></box></track>'
    return (f'<annotations><meta><task><original_size><width>320</width><height>180</height></original_size></task></meta>'
            f'<track id="0" label="person">{p1}</track><track id="1" label="person">{p2}</track>{unnamed}</annotations>')


def test_visible_keyframes_are_chosen_a_second_apart_and_crops_show_the_right_person(tmp_path):
    clip = make_clip(tmp_path / "D001.mp4")
    item = {"item_id": "D001", "session_id": "CR1_20260917_0900", "camera": "F01", "date": "2026-09-17"}
    report = export_crops(export_xml(), clip, tmp_path / "gallery", item)
    folder = tmp_path / "gallery" / "CR1_20260917_0900"
    meta = read_csv(folder / "meta.csv")
    p1 = [r for r in meta if r["local_id"] == "P1"]
    assert 3 <= len(p1) <= 5 and all(r["visibility"] == "visible" for r in p1)
    frames = sorted(int(r["frame"]) for r in p1)
    assert all(f % 10 == 0 for f in frames) and all(b - a >= FPS for a, b in zip(frames, frames[1:]))
    assert report["people"] == 2 and report["unnamed_tracks"] == 1
    red = cv2.imread(str(folder / p1[0]["file"]))
    assert red.shape[0] == 100 and red.shape[1] == 60
    assert red[:, :, 2].mean() > 150 and red[:, :, 0].mean() < 90, "the crop of P1 is the red square"
    blue = cv2.imread(str(folder / next(r["file"] for r in meta if r["local_id"] == "P2")))
    assert blue[:, :, 0].mean() > 150


def test_running_again_replaces_and_a_second_clip_tops_up_to_five(tmp_path):
    clip = make_clip(tmp_path / "D001.mp4")
    item = {"item_id": "D001", "session_id": "S", "camera": "F01", "date": "2026-09-17"}
    export_crops(export_xml(), clip, tmp_path / "g", item)
    export_crops(export_xml(), clip, tmp_path / "g", item)
    first = read_csv(tmp_path / "g" / "S" / "meta.csv")
    assert len(first) == len({r["file"] for r in first}) and len([r for r in first if r["local_id"] == "P1"]) <= 5
    export_crops(export_xml(), clip, tmp_path / "g", {**item, "item_id": "D002"})
    both = read_csv(tmp_path / "g" / "S" / "meta.csv")
    assert max(sum(1 for r in both if r["local_id"] == p) for p in ("P1", "P2")) <= 5
    assert len(list((tmp_path / "g" / "S").glob("*.jpg"))) == len(both)


def test_parse_skips_outside_boxes_and_upper_cases_ids():
    boxes, size, unnamed = parse_export(export_xml())
    assert size == (320, 180) and unnamed == 1
    assert max(b.frame for b in boxes if b.local_id == "P1") == 140 and {b.local_id for b in boxes} == {"P1", "P2"}
