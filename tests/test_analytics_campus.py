"""Phase A P2, the campus set: every analytic on synthetic records with known answers, so Phase B
only connects campus data. No footage is involved."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from parallax.analytics import campus
from parallax.api.app import create_app
from parallax.core.config import Settings
from parallax.core.context import Context

TZ = ZoneInfo("Asia/Karachi")
# Monday 7 December 2026, a class in room A-101 from 09:00 to 10:00.
START = datetime(2026, 12, 7, 9, 0, tzinfo=TZ).timestamp()
END = START + 3600


def _ctx(tmp_path, timetable: bool = True) -> Context:
    tt = tmp_path / "timetable.csv"
    tt.write_text("room,weekday,start,end,section,course_code,course_title\nA-101,mon,09:00,10:00,BSDS-5A,DS-301,Machine Learning\n")
    rooms = tmp_path / "rooms.csv"
    rooms.write_text("camera_id,room,kind\ncam_a,A-101,classroom\ncor_1,Corridor 1,corridor\ncor_2,Corridor 2,corridor\n")
    s = Settings(site="campus_test", data_class="campus", strict_models=False,
                 timetable={"timetable_file": str(tt), "rooms_file": str(rooms)} if timetable else {},
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    return Context.from_settings(s)


def _class(ctx):
    """P1 on time all hour, P2 arrives 15 minutes late, P3 leaves 20 minutes early, T1 teaches."""
    for k in range(0, 3600, 120):
        t = START + k
        campus.record_behaviour(ctx, "cam_a", t + 5, "P1", "student", "sitting", "using_phone" if k < 600 else "writing", objects=["laptop"])
        if k >= 900:
            campus.record_behaviour(ctx, "cam_a", t + 6, "P2", "student", "sitting", "head_down", objects=["backpack"])
        if k < 2400:
            campus.record_behaviour(ctx, "cam_a", t + 7, "P3", "student", "sitting", "reading")
        campus.record_behaviour(ctx, "cam_a", t + 8, "T1", "teacher", "standing", teacher_activity="writing_on_board" if k < 1800 else "explaining")


def test_records_accept_only_the_guide_vocabulary(tmp_path):
    ctx = _ctx(tmp_path)
    with pytest.raises(campus.RecordError, match="activity"):
        campus.record_behaviour(ctx, "cam_a", START, "P1", "student", "sitting", "sleeping")
    with pytest.raises(campus.RecordError, match="object"):
        campus.record_behaviour(ctx, "cam_a", START, "P1", "student", "sitting", objects=["phone"])
    with pytest.raises(campus.RecordError, match="room_state"):
        campus.record_scene(ctx, "cam_a", START, "lecture")
    with pytest.raises(campus.RecordError, match="ends before"):
        campus.record_notable(ctx, "cam_a", START, START - 1, "safety")


def test_attendance_and_punctuality_follow_the_timetable(tmp_path):
    ctx = _ctx(tmp_path)
    _class(ctx)
    att = campus.compute(ctx, "attendance", START - 3600, END + 3600)
    assert len(att["rows"]) == 1
    row = att["rows"][0]
    assert row["section"] == "BSDS-5A" and row["cameras"] == ["cam_a"]
    assert row["present"] == 4 and row["peak_visible"] == 4  # three students and the teacher
    p = campus.compute(ctx, "punctuality", START - 3600, END + 3600)["rows"][0]
    assert p["late"] == ["P2"] and p["early_exit"] == ["P3"]
    assert p["late_ready"] and p["early_exit_ready"]


def _tracklet(ctx, tid: str, start: float, end: float, gid=None) -> None:
    ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam_a", "start_ts": start, "end_ts": end, "global_id": gid},
                  camera_id="cam_a", ts=start, global_id=gid)


def test_unnamed_track_fragments_are_not_counted_as_people(tmp_path):
    """Two identified people sit through the class while the tracker also leaves 30 short tracks it
    could not name, three at a time. Counting each fragment as a person once turned a class of about
    fifty into several hundred; attendance counts the two people, reports the fragments apart, and
    the head count is the most boxes in view at once."""
    ctx = _ctx(tmp_path)
    _tracklet(ctx, "cam_a:1:0", START, END, "P1")
    _tracklet(ctx, "cam_a:2:0", START, END, "P2")
    for i in range(30):
        t = START + 100 + (i // 3) * 300
        _tracklet(ctx, f"cam_a:{100 + i}:{i}", t, t + 40)
    row = campus.compute(ctx, "attendance", START - 3600, END + 3600)["rows"][0]
    assert row["present"] == 2 and row["unidentified_fragments"] == 30
    assert row["peak_visible"] == 5  # the two people and three fragments at once
    p = campus.compute(ctx, "punctuality", START - 3600, END + 3600)["rows"][0]
    assert p["present"] == 2 and p["late"] == [] and p["early_exit"] == []


def test_punctuality_waits_for_the_footage_before_calling_someone_late_or_early(tmp_path):
    """A class still being replayed, or a camera whose footage starts partway through it, has not
    been seen in full yet: nobody already present should be called late or an early exit just
    because the window has not reached the part of the class that would prove it either way."""
    ctx = _ctx(tmp_path)
    for k in range(0, 300, 120):
        t = START + k
        campus.record_behaviour(ctx, "cam_a", t + 5, "P1", "student", "sitting", "writing")
    p = campus.compute(ctx, "punctuality", START - 3600, END + 3600)["rows"][0]
    assert p["late"] == [] and p["early_exit"] == []
    assert p["early_exit_share"] is None
    assert p["early_exit_ready"] is False
    # Footage already covers the class's own start, so a late arrival can still be told apart:
    # P1 really was on time, which is a fact the little footage we have already proves.
    assert p["late_ready"] is True and p["late_share"] == 0.0


def test_phones_and_heads_down_are_counted_per_two_minute_bin(tmp_path):
    ctx = _ctx(tmp_path)
    _class(ctx)
    row = campus.compute(ctx, "phones_and_heads_down", START, END)["rows"][0]
    first, late = row["series"][0], row["series"][10]
    assert (first["visible"], first["phones"], first["heads_down"]) == (2, 1, 0)
    assert (late["visible"], late["phones"], late["heads_down"]) == (3, 0, 1)
    assert 0 < row["phone_share"] < row["heads_down_share"] + 1


def test_activity_mix_teacher_activity_and_objects(tmp_path):
    ctx = _ctx(tmp_path)
    _class(ctx)
    mix = {r["person"]: r["shares"] for r in campus.compute(ctx, "activity_mix", START, END)["rows"]}
    assert mix["P1"] == {"using_phone": 5 / 30, "writing": 25 / 30} and mix["P3"] == {"reading": 1.0}
    assert "T1" not in mix
    teach = campus.compute(ctx, "teacher_activity", START, END)["rows"][0]["shares"]
    assert teach == {"writing_on_board": 0.5, "explaining": 0.5}
    obj = campus.compute(ctx, "object_share", START, END)["rows"][0]
    assert obj["students"] == 3 and obj["laptop_share"] == pytest.approx(1 / 3) and obj["bag_share"] == pytest.approx(1 / 3)


def test_room_state_is_compared_with_the_timetable(tmp_path):
    ctx = _ctx(tmp_path)
    campus.record_scene(ctx, "cam_a", START - 1800, "empty")
    campus.record_scene(ctx, "cam_a", START + 60, "class_in_progress")
    campus.record_scene(ctx, "cam_a", START + 1800, "class_in_progress")
    campus.record_scene(ctx, "cam_a", START + 3000, "class_in_progress")
    campus.record_scene(ctx, "cam_a", END + 600, "break")  # agrees: nothing is scheduled then
    row = campus.compute(ctx, "room_state", START - 3600, END + 3600)["rows"][0]
    assert [s["room_state"] for s in row["segments"]] == ["empty", "class_in_progress", "break"]
    assert row["seconds"]["class_in_progress"] == pytest.approx(END + 600 - START - 60)
    assert row["agrees_with_timetable"] == 1.0



def test_a_room_state_does_not_hold_across_a_night_without_records(tmp_path):
    ctx = _ctx(tmp_path)
    campus.record_scene(ctx, "cam_a", START - 600, "empty")
    campus.record_scene(ctx, "cam_a", START + 86_400 - 600, "empty")  # the next morning
    row = campus.compute(ctx, "room_state", START - 3600, START + 86_400)["rows"][0]
    assert row["seconds"]["empty"] == pytest.approx(1800.0), "one record speaks for at most scene_hold_seconds"
    assert len(row["segments"]) == 2, "a gap in observation splits the segment"


def test_corridor_flows_and_unusual_events(tmp_path):
    ctx = _ctx(tmp_path)
    for i in range(3):
        campus.record_passage(ctx, "cor_1", START + 10 * i, f"P{i}", "in")
    campus.record_passage(ctx, "cor_2", START + 30, "P0", "out")
    campus.record_passage(ctx, "cam_a", START + 40, "P0", "in")  # a classroom camera is not a corridor
    flows = campus.compute(ctx, "corridor_flows", START - 60, END)
    assert flows["cameras"] == ["cor_1", "cor_2"]
    assert {(r["camera_id"], r["in"], r["out"]) for r in flows["rows"]} == {("cor_1", 3, 0), ("cor_2", 0, 1)}
    campus.record_notable(ctx, "cor_1", START, START + 20, "safety")
    ctx.store.put("event", "e1", {"event_id": "e1", "kind": "fall", "camera_id": "cor_1", "ts_start": START + 5}, camera_id="cor_1", ts=START + 5)
    row = campus.compute(ctx, "unusual_events", START - 60, END)["rows"][0]
    assert row["week"] == "2026-W50" and row["events"] == {"fall": 1} and row["notable"] == {"safety": 1} and row["total"] == 2


def test_recognition_quality_is_sliced_by_attire(tmp_path):
    ctx = _ctx(tmp_path)

    def track(tid, gid, verdict, gt, outer):
        doc = {"tracklet_id": tid, "camera_id": "cam_a", "start_ts": START, "end_ts": START + 10, "global_id": gid, "verdict": verdict,
               "gt_identity": gt, "attributes": {"outer_layer": outer, "head_covering": "cannot_see"}}
        ctx.store.put("tracklet", tid, doc, camera_id="cam_a", ts=START, global_id=gid, status=verdict)

    track("t1", "P1", "known", "A", "abaya")
    track("t2", "P1", "known", "A", "abaya")
    track("t3", "P9", "unknown", "A", "abaya")  # the same person under a new id
    track("t4", "P2", "known", "B", "none")
    rows = {(r["attribute"], r["value"]): r for r in campus.compute(ctx, "recognition_by_attire", START - 1, END)["rows"]}
    assert ("head_covering", "cannot_see") not in rows
    abaya = rows[("outer_layer", "abaya")]
    assert abaya["tracklets"] == 3 and abaya["known_share"] == pytest.approx(2 / 3) and abaya["correct_share"] == pytest.approx(2 / 3)
    assert rows[("outer_layer", "none")]["correct_share"] == 1.0


def test_without_a_timetable_class_analytics_say_why(tmp_path):
    ctx = _ctx(tmp_path, timetable=False)
    out = campus.compute(ctx, "attendance", START, END)
    assert out["rows"] == [] and "timetable" in out["rows_note"]
    assert "corridor" in campus.compute(ctx, "corridor_flows", START, END)["rows_note"]


def test_api_serves_the_campus_set(tmp_path):
    ctx = _ctx(tmp_path)
    _class(ctx)
    client = TestClient(create_app(ctx, start_live=False))
    cat = client.get("/api/analytics").json()
    names = {a["name"]: a["set"] for a in cat["analytics"]}
    assert names["attendance"] == "campus" and names["occupancy"] == "public" and cat["has_timetable"] is True
    body = client.get("/api/analytics/attendance", params={"section": "BSDS-5A"}).json()
    assert body["set"] == "campus" and body["rows"][0]["present"] == 4 and body["source"] and body["ground_truth"]
    assert client.get("/api/analytics/attendance", params={"section": "OTHER"}).json()["rows"] == []


def test_a_synthetic_site_says_so_and_the_generator_refuses_a_real_one(tmp_path):
    from typer.testing import CliRunner

    from parallax.cli.main import app

    ctx = _ctx(tmp_path)
    ctx.settings.analytics.synthetic = True
    client = TestClient(create_app(ctx, start_live=False))
    assert client.get("/api/analytics").json()["synthetic"] is True
    site = tmp_path / "real.yaml"
    site.write_text("site: real\ndata_class: public\n")
    out = CliRunner().invoke(app, ["demo", "classes", "--site", str(site)])
    assert out.exit_code == 1 and "synthetic" in out.output


def test_class_detail_lists_each_person_with_times_activities_and_a_register_suggestion(tmp_path):
    ctx = _ctx(tmp_path)
    _class(ctx)
    d = campus.class_detail(ctx, "A-101", START)
    assert d["found"] and d["section"] == "BSDS-5A"
    rows = {r["person"]: r for r in d["rows"]}
    assert set(rows) == {"P1", "P2", "P3", "T1"}
    assert rows["T1"]["role"] == "teacher" and d["teacher_ids"] == ["T1"]
    # P1 is seen all hour: suggested present. P2 came late and P3 left early, so both go to review.
    assert rows["P1"]["recommendation"] == "present"
    assert rows["P2"]["late"] and rows["P2"]["recommendation"] == "review"
    assert rows["P3"]["left_early"] and rows["P3"]["recommendation"] == "review"
    # P1 had a phone out for the first ten minutes (5 of 30 samples) and wrote for the rest.
    assert rows["P1"]["activity_shares"]["using_phone"] == pytest.approx(5 / 30)
    assert rows["P1"]["on_task_share"] == pytest.approx(25 / 30)
    assert rows["P2"]["on_task_share"] == 0.0  # head down every sample
    assert d["on_task_students"] == 2 and d["students_with_samples"] == 3
    assert d["series"] and all(b["seen"] >= b["on_task"] for b in d["series"])
    assert campus.class_detail(ctx, "A-101", START + 60)["found"] is False
    client = TestClient(create_app(ctx, start_live=False))
    assert client.get("/api/analytics/class", params={"room": "A-101", "start": START}).json()["suggest_present"] == 2
    assert client.get("/api/analytics/class", params={"room": "A-101", "start": START + 60}).status_code == 404



def test_a_class_mode_is_set_by_a_person_and_the_footage_only_suggests_it(tmp_path):
    from parallax.analytics import class_mode

    ctx = _ctx(tmp_path)
    for k in range(0, 3600, 120):  # Nine students writing or heads down all hour: it looks like a written test.
        for i in range(9):
            campus.record_behaviour(ctx, "cam_a", START + k + i, f"S{i}", "student", "sitting", "writing" if i % 2 else "head_down")
    d = campus.class_detail(ctx, "A-101", START)
    assert d["mode"]["mode"] == "lecture" and d["mode"]["set_by"] is None
    assert d["mode_suggestion"]["mode"] == "closed_book" and "cannot tell" in d["mode_suggestion"]["reason"]
    with pytest.raises(class_mode.ModeError):
        class_mode.set_mode(ctx, "A-101", START, "exam_maybe", "operator")
    client = TestClient(create_app(ctx, start_live=False))
    assert client.put("/api/classes/mode", json={"room": "A-101", "start": START, "mode": "open_book"}).status_code == 200
    assert campus.class_detail(ctx, "A-101", START)["mode"]["mode"] == "open_book"
    assert ctx.log.records(kind="class_mode_set")


def test_a_class_page_lists_the_phone_and_crowding_alerts_of_its_room_only(tmp_path):
    ctx = _ctx(tmp_path)
    _class(ctx)
    for eid, kind, cam, ts in (("e1", "phone_use", "cam_a", START + 300), ("e2", "crowding", "cam_a", START + 900),
                               ("e3", "phone_use", "cor_1", START + 400), ("e4", "phone_use", "cam_a", START + 4000)):
        ctx.store.put("event", eid, {"event_id": eid, "kind": kind, "camera_id": cam, "ts_start": ts, "severity": "low", "status": "confirmed",
                                     "payload": {}}, camera_id=cam, ts=ts)
    alerts = campus.class_detail(ctx, "A-101", START)["alerts"]
    assert [(a["event_id"], a["kind"]) for a in alerts] == [("e1", "phone_use"), ("e2", "crowding")]
