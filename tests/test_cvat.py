"""CVAT export, import and the round trip, against a mock CVAT server (no real CVAT is used here)."""

from __future__ import annotations

import io
import json
import re
import zipfile

import cv2
import httpx
import numpy as np
import pytest

from parallax.core.config import Settings
from parallax.core.eventlog import EventLog
from parallax.core.footage import FootageGuard, FootageWriteRefused, snapshot_tree
from parallax.core.store import Store
from parallax.pipelines.annotation import cvat as cv
from parallax.pipelines.data.annotate import TrackRow, read_mot


def make_video(path, n=30, w=320, h=240, fps=10.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n):
        img = np.full((h, w, 3), 90, np.uint8)
        cv2.rectangle(img, (10 + 3 * i, 40), (50 + 3 * i, 150), (200, 200, 50), -1)
        wr.write(img)
    wr.release()
    return path


def stage1_rows():
    rows = []
    for f in range(1, 31):
        rows.append(TrackRow(f, 7, 10 + 3 * (f - 1), 40, 40, 110, 0.9))
        if f >= 10:
            rows.append(TrackRow(f, 12, 200, 60, 30, 90, 0.8))
    return rows


@pytest.fixture
def env(tmp_path):
    footage = tmp_path / "footage"
    video = make_video(footage / "cam1.mp4")
    work = tmp_path / "work"
    store = Store(f"sqlite:///{(tmp_path / 'db' / 's.db').as_posix()}", str(tmp_path / "ev"))
    log = EventLog(tmp_path / "log.jsonl")
    clip = {"clip_id": "clip-1", "video_id": "cam1", "start_s": 0.0, "end_s": 3.0, "fps": 10.0, "start_frame": 0, "end_frame": 30}
    return footage, video, work, store, log, clip, FootageGuard.for_roots([footage])


def test_xml_round_trip_keeps_ids_and_scale():
    rows = stage1_rows()
    xml = cv.build_cvat_xml(rows, 160, 120, 30, scale=0.5)
    got = cv.parse_cvat_xml(xml, scale=0.5)
    assert sorted(got) == [7, 12]  # the original ids, not CVAT's 0, 1
    first = got[7][0]
    assert (first["frame"], first["x"], first["y"], first["w"], first["h"]) == (1, 10.0, 40.0, 40.0, 110.0)
    assert [s["frame"] for s in got[12]] == list(range(10, 31))


def test_xml_gap_ends_the_track_and_outside_shapes_are_dropped():
    rows = [TrackRow(f, 1, 5, 5, 10, 10, 1.0) for f in (1, 2, 3, 80, 81)]
    xml = cv.build_cvat_xml(rows, 100, 100, 100, gap_frames=30)
    assert 'outside="1"' in xml
    got = cv.parse_cvat_xml(xml)
    assert [s["frame"] for s in got[1]] == [1, 2, 3, 80, 81]


def test_a_track_drawn_in_cvat_without_the_attribute_is_new():
    xml = cv.build_cvat_xml(stage1_rows(), 320, 240, 30)
    xml = xml.replace("</annotations>", '<track id="9" label="person" source="manual"><box frame="3" outside="0" occluded="0" keyframe="1" xtl="1" ytl="2" xbr="11" ybr="22" z_order="0"></box></track></annotations>')
    got = cv.parse_cvat_xml(xml)
    assert ("new", 9) in got and 7 in got


def mot_zip(lines):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("gt/gt.txt", "".join(lines))
        zf.writestr("gt/labels.txt", "person\n")
    return buf.getvalue()


def test_mot_ids_are_mapped_back_by_overlap():
    rows = stage1_rows()
    # CVAT renumbers: original 7 becomes 1 and original 12 becomes 2 (and swaps are possible), plus one new track.
    lines = []
    for r in rows:
        new_id = {7: 2, 12: 1}[r.track_id]
        lines.append(f"{r.frame},{new_id},{r.x:.1f},{r.y:.1f},{r.w:.1f},{r.h:.1f},1,1,1.0\n")
    lines.append("5,3,250.0,150.0,20.0,40.0,1,1,1.0\n")
    ret = cv.parse_cvat_mot11(mot_zip(lines))
    orig = {}
    for r in rows:
        orig.setdefault(r.track_id, []).append(r)
    mapped = cv.remap_by_overlap(ret, orig)
    assert sorted(k for k in mapped if not isinstance(k, tuple)) == [7, 12]
    assert len(mapped[7]) == 30 and len(mapped[12]) == 21
    assert any(isinstance(k, tuple) for k in mapped)


def test_prepare_clip_writes_only_to_the_work_area_and_footage_is_unchanged(env):
    footage, video, work, store, log, clip, guard = env
    before = snapshot_tree(footage)
    m = cv.prepare_clip(clip, video, stage1_rows(), work, store, log, {"annotator": "perception"}, guard=guard, max_width=160)
    assert snapshot_tree(footage) == before
    assert m["footage_integrity"][str(footage.resolve())]["unchanged"] is True
    assert (work / m["proxy"]).exists() and (work / m["xml"]).exists() and (work / m["mot11"]).exists()
    assert m["scale"] == pytest.approx(0.5) and m["proxy_size"] == [160, 120]
    doc = store.get(cv.TRACK_KIND, "clip-1/7")
    assert doc["origin"] == "auto" and doc["produced_by"] == {"annotator": "perception"} and len(doc["rows"]) == 30
    assert any(r["kind"] == "cvat_clip_prepared" for r in log._read_raw())


def test_a_work_area_inside_the_footage_root_is_refused(env):
    footage, video, _work, store, log, clip, guard = env
    with pytest.raises(FootageWriteRefused):
        cv.prepare_clip(clip, video, stage1_rows(), footage / "cvat_work", store, log, {}, guard=guard)
    assert not (footage / "cvat_work").exists() and not (footage / "proxies").exists()


class MockCvat:
    """Just enough of the CVAT REST API: login, task, data, annotation import, export, requests."""

    def __init__(self, correct=None):
        self.tasks: dict[int, dict] = {}
        self.requests: dict[str, dict] = {}
        self.correct = correct or (lambda xml: xml)
        self.seen: list[str] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        path, method = req.url.path, req.method
        self.seen.append(f"{method} {path}")
        if path == "/api/auth/login":
            return httpx.Response(200, json={"key": "k"}, headers={"set-cookie": "csrftoken=abc; Path=/"})
        assert req.headers.get("authorization") == "Token k"
        if method == "POST" and path == "/api/tasks":
            body = json.loads(req.content)
            tid = len(self.tasks) + 1
            self.tasks[tid] = {"name": body["name"], "labels": body["labels"]}
            return httpx.Response(201, json={"id": tid})
        m = re.fullmatch(r"/api/tasks/(\d+)/(data|annotations|dataset/export)", path)
        if m:
            tid, what = int(m.group(1)), m.group(2)
            if what == "data":
                assert b"client_files[0]" in req.content
                self.tasks[tid]["video"] = True
            elif what == "annotations":
                fmt = req.url.params["format"]
                body = req.content
                # The real CVAT v2.82 refuses the export name on import and a filename query on a direct upload.
                if fmt not in ("CVAT 1.1", "MOT 1.1"):
                    return httpx.Response(400, json=[f"Unknown input format '{fmt}'"])
                if "filename" in req.url.params:
                    return httpx.Response(400, json=["No such file were uploaded"])
                self.tasks[tid]["format"] = fmt
                if fmt == "CVAT 1.1":
                    self.tasks[tid]["xml"] = body[body.index(b"<?xml"):].split(b"\r\n--")[0].decode()
                else:
                    self.tasks[tid]["mot"] = True
            else:
                fmt = req.url.params["format"]
                self.requests[f"rq{tid}"] = {"status": "finished", "result_url": f"/api/results/{tid}", "format": fmt}
                return httpx.Response(202, json={"rq_id": f"rq{tid}"})
            self.requests[f"imp{tid}"] = {"status": "finished"}
            return httpx.Response(202, json={"rq_id": f"imp{tid}"})
        m = re.fullmatch(r"/api/requests/(.+)", path)
        if m:
            return httpx.Response(200, json=self.requests[m.group(1)])
        m = re.fullmatch(r"/api/results/(\d+)", path)
        if m:
            t = self.tasks[int(m.group(1))]
            import io
            import zipfile

            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("annotations.xml", self.correct(t["xml"]))
            return httpx.Response(200, content=buf.getvalue())
        return httpx.Response(404, json={"detail": path})


def edit_xml(xml: str) -> str:
    """Move track 7 by 20 pixels on every frame, delete track 12, and add a new track drawn by hand."""
    out = []
    drop = False
    for line in xml.splitlines():
        if '<track id="1"' in line:
            drop = True
        if not drop:
            out.append(re.sub(r'xtl="([\d.]+)"', lambda m: f'xtl="{float(m.group(1)) + 20:.2f}"', line) if "<box" in line and 'track id="0"' not in line else line)
        if drop and "</track>" in line:
            drop = False
    out.insert(-1, '<track id="5" label="person" source="manual"><box frame="2" outside="0" occluded="0" keyframe="1" xtl="1" ytl="2" xbr="31" ybr="42" z_order="0"></box></track>')
    return "\n".join(out)


def test_round_trip_with_a_mock_cvat(env, monkeypatch):
    footage, video, work, store, log, clip, guard = env
    before = snapshot_tree(footage)
    server = MockCvat(correct=edit_xml)
    client = cv.CvatClient("http://lab-cvat:8080", "u", "p", transport=httpx.MockTransport(server), poll_seconds=0.0)
    manifest = cv.prepare_clip(clip, video, stage1_rows(), work, store, log, {"annotator": "perception", "mot_sha256": "abc"}, guard=guard, max_width=160)
    task_id = cv.push_clip(client, manifest, work, store, log)
    assert server.tasks[task_id]["video"] and server.tasks[task_id]["labels"][0]["name"] == "person"
    assert store.get(cv.TASK_KIND, "clip-1")["cvat_task_id"] == task_id

    summary = cv.import_corrected(client, "clip-1", store, log, reviewer="annotator-3")
    assert summary["tracks_corrected"] == 1 and summary["tracks_removed"] == 1 and summary["tracks_new"] == 1
    assert summary["ids_preserved"] == [7]  # track 7 kept its id although it was edited
    t7 = store.get(cv.TRACK_KIND, "clip-1/7")
    assert t7["origin"] == "corrected" and t7["produced_by"]["stage1"]["annotator"] == "perception" and t7["produced_by"]["cvat_task_id"] == task_id
    assert t7["produced_by"]["reviewer"] == "annotator-3"
    assert t7["rows"][0][1] == pytest.approx(50.0, abs=0.5)  # 10 + 20 proxy pixels, which is 40 source pixels at scale 0.5
    assert store.get(cv.TRACK_KIND, "clip-1/12")["origin"] == "removed"
    new_ids = [d["track_id"] for d in store.query(cv.TRACK_KIND) if d["origin"] == "new"]
    assert new_ids == [13]  # a new id above every existing one
    kinds = [r["kind"] for r in log._read_raw()]
    assert kinds == ["cvat_clip_prepared", "cvat_task_created", "cvat_video_uploaded", "cvat_tracks_imported_to_cvat",
                     "cvat_annotations_exported", "cvat_tracks_imported_to_store"]
    assert snapshot_tree(footage) == before


def test_an_untouched_export_reports_every_track_unchanged(env):
    footage, video, work, store, log, clip, guard = env
    server = MockCvat()
    client = cv.CvatClient("http://lab-cvat:8080", "u", "p", transport=httpx.MockTransport(server), poll_seconds=0.0)
    manifest = cv.prepare_clip(clip, video, stage1_rows(), work, store, log, {"annotator": "perception"}, guard=guard, max_width=160)
    cv.push_clip(client, manifest, work, store, log)
    s = cv.import_corrected(client, "clip-1", store, log)
    assert (s["tracks_unchanged"], s["tracks_corrected"], s["tracks_new"], s["tracks_removed"]) == (2, 0, 0, 0)
    assert s["ids_preserved"] == [7, 12]


def test_mot_format_round_trip(env):
    footage, video, work, store, log, clip, guard = env
    manifest = cv.prepare_clip(clip, video, stage1_rows(), work, store, log, {"annotator": "perception"}, guard=guard, max_width=160)
    task = store.get(cv.TASK_KIND, "clip-1") or {}
    assert task == {}
    store.put(cv.TASK_KIND, "clip-1", {"clip_id": "clip-1", "scale": manifest["scale"], "produced_by": {"annotator": "perception"}, "cvat_task_id": 1, "format": cv.MOT_FORMAT})
    payload = (work / manifest["mot11"]).read_bytes()
    # Simulate CVAT renumbering the two tracks.
    names = zipfile.ZipFile(io.BytesIO(payload)).read("gt/gt.txt").decode().splitlines()
    swapped = [re.sub(r"^(\d+),(7|12),", lambda m: f"{m.group(1)},{1 if m.group(2) == '7' else 2},", ln) + "\n" for ln in names]
    s = cv.ingest_export(mot_zip(swapped), cv.MOT_FORMAT, "clip-1", store, log)
    assert s["ids_preserved"] == [7, 12] and s["tracks_new"] == 0


def test_the_mot_file_in_the_cvat_zip_matches_the_plain_mot_reader(env, tmp_path):
    _f, video, work, store, log, clip, guard = env
    m = cv.prepare_clip(clip, video, stage1_rows(), work, store, log, {}, guard=guard, max_width=320)
    with zipfile.ZipFile(work / m["mot11"]) as zf:
        assert zf.read("gt/labels.txt").decode().strip() == "person"
        first = zf.read("gt/gt.txt").decode().splitlines()[0].split(",")
    assert first[:2] == ["1", "7"]
    out = tmp_path / "x.txt"
    out.write_text("1,7,10.0,40.0,40.0,110.0,0.9,-1,-1,-1\n")
    assert read_mot(out)[0].track_id == 7


def test_config_comes_from_settings_and_the_environment_and_refuses_off_lab_hosts():
    s = Settings()
    s.annotation.cvat.base_url = "http://localhost:8080"
    cfg = cv.resolve_config(s, env={"CVAT_USERNAME": "u", "CVAT_PASSWORD": "p"})
    assert cfg.base_url == "http://localhost:8080" and cfg.username == "u"
    with pytest.raises(cv.CvatError, match="CVAT_USERNAME"):
        cv.resolve_config(s, env={})
    s.annotation.cvat.base_url = "https://cvat.example.com"
    with pytest.raises(cv.CvatError, match="not on the lab network"):
        cv.resolve_config(s, env={"CVAT_USERNAME": "u", "CVAT_PASSWORD": "p"})
    s.data_class = "public"
    assert cv.resolve_config(s, env={"CVAT_USERNAME": "u", "CVAT_PASSWORD": "p"}).base_url == "https://cvat.example.com"


def test_no_base_url_is_hard_coded_in_the_client():
    with pytest.raises(cv.CvatError):
        cv.CvatClient("", "u", "p")


def test_a_zipped_export_and_a_bare_xml_export_both_parse():
    import io
    import zipfile

    xml = "<annotations><version>1.1</version></annotations>"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("annotations.xml", xml)
    assert cv.xml_text_from_export(buf.getvalue()) == xml, "CVAT v2.82 sends a zip"
    assert cv.xml_text_from_export(xml.encode()) == xml, "older servers and the mock send bare XML"
    empty = io.BytesIO()
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("other.txt", "x")
    with pytest.raises(cv.CvatError, match="no annotations.xml"):
        cv.xml_text_from_export(empty.getvalue())


def test_the_track_id_attribute_is_per_box_and_import_uses_cvats_import_name():
    assert "<mutable>True</mutable>" in cv.build_cvat_xml([], 10, 10, 1)
    assert cv.XML_IMPORT_FORMAT == "CVAT 1.1" and cv.XML_FORMAT == "CVAT for video 1.1"
