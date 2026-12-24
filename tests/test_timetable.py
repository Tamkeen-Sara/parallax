"""Timetable and room map: parsing, lookups by room and time, and the API that the live wall uses."""

from __future__ import annotations

import threading
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from parallax.api.app import create_app
from parallax.core.timetable import TimetableError, load_rooms, load_timetable
from tests.test_annotation_engine import make_ctx

KHI = ZoneInfo("Asia/Karachi")

TIMETABLE = """room,weekday,start,end,section,course_code,course_title
CR1,Monday,09:00,10:00,CS-15E,CS101,Programming
CR1,Mon,10:00,11:00,CS-15F,CS101,Programming
CR2,Tue,9:00 AM,10:30 AM,CS-15E,MT102,Calculus
"""
ROOMS = """camera_id,room,kind
cam_cr1,CR1,classroom
cam_cr2,CR2,classroom
cam_corridor,Corridor,corridor
"""


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture()
def tt(tmp_path):
    return load_timetable(write(tmp_path, "t.csv", TIMETABLE), write(tmp_path, "r.csv", ROOMS))


def monday(h, m=0):  # 2026-11-16 is a Monday
    return datetime(2026, 11, 16, h, m, tzinfo=KHI)


def test_session_at_a_room_and_time(tt):
    assert tt.session_at("CR1", monday(9, 30)).label == "CS-15E CS101"
    assert tt.session_at("CR1", monday(10, 0)).section == "CS-15F", "the end time is exclusive, so the next class starts at 10:00"
    assert tt.session_at("CR1", monday(12)) is None
    assert tt.session_at("CR2", monday(9, 30)) is None, "CR2 has its class on Tuesday"


def test_camera_to_session_uses_the_footage_clock(tt):
    assert tt.session_for_camera("cam_cr1", monday(9, 15).timestamp()).course_code == "CS101"
    assert tt.session_for_camera("cam_corridor", monday(9, 15).timestamp()) is None
    assert tt.session_for_camera("no_such_camera", monday(9, 15).timestamp()) is None


def test_slots_where_and_occurrences_over_two_weeks(tt):
    mine = tt.slots_where(section="CS-15E")
    assert [s.room for s in mine] == ["CR1", "CR2"]
    first, last = datetime(2026, 11, 16, tzinfo=KHI), datetime(2026, 11, 27, tzinfo=KHI)
    mondays = tt.occurrences(mine[0], first, last)
    assert len(mondays) == 2, "two Mondays in a two week span"
    assert datetime.fromtimestamp(mondays[0][0], KHI).strftime("%H:%M") == "09:00"


def test_check_reports_overlaps_and_unmapped_rooms(tmp_path):
    text = TIMETABLE + "CR1,Mon,09:30,10:30,CS-15G,CS101,Programming\nCR9,Wed,09:00,10:00,CS-15E,CS101,\n"
    t = load_timetable(write(tmp_path, "t.csv", text), write(tmp_path, "r.csv", ROOMS))
    problems = t.check()
    assert any("overlap in CR1" in p for p in problems)
    assert any("CR9" in p and "no camera" in p for p in problems)


def test_a_bad_file_names_the_line(tmp_path):
    bad = TIMETABLE + "CR1,Funday,09:00,10:00,CS-15E,CS101,\n"
    with pytest.raises(TimetableError, match="t.csv line 5.*Funday"):
        load_timetable(write(tmp_path, "t.csv", bad))
    with pytest.raises(TimetableError, match="not after start"):
        load_timetable(write(tmp_path, "t.csv", TIMETABLE + "CR1,Mon,11:00,10:00,CS-15E,CS101,\n"))
    with pytest.raises(TimetableError, match="missing column"):
        load_timetable(write(tmp_path, "t.csv", "room,weekday\nCR1,Mon\n"))
    with pytest.raises(TimetableError, match="mapped twice"):
        load_rooms(write(tmp_path, "r.csv", ROOMS + "cam_cr1,CR3,classroom\n"))


def test_columns_that_could_hold_names_are_ignored_and_reported(tmp_path):
    text = "room,weekday,start,end,section,course_code,students\nCR1,Mon,09:00,10:00,CS-15E,CS101,Some Student\n"
    t = load_timetable(write(tmp_path, "t.csv", text))
    assert t.ignored_columns == ["students"]
    assert "Some Student" not in str([s.to_dict() for s in t.slots])


def test_the_published_teacher_of_a_class_is_kept_on_the_class(tmp_path):
    # Decision DEC-12 (v0.6): the instructor the university timetable names for a section is
    # shown with the class. It belongs to the class, never to a tracked person's id.
    text = "room,weekday,start,end,section,course_code,teacher\nCR1,Mon,09:00,10:00,CS-15E,CS101,Dr Someone\n"
    t = load_timetable(write(tmp_path, "t.csv", text))
    assert t.ignored_columns == []
    assert t.slots[0].teacher == "Dr Someone" and t.slots[0].to_dict()["teacher"] == "Dr Someone"


def _client(tmp_path, sim_time):
    ctx = make_ctx(tmp_path)
    ctx.settings.timetable.timetable_file = str(write(tmp_path, "t.csv", TIMETABLE))
    ctx.settings.timetable.rooms_file = str(write(tmp_path, "r.csv", ROOMS))
    cams = {"cam_cr1": SimpleNamespace(camera_id="cam_cr1", name="CR1", location="", site="s"),
            "cam_corridor": SimpleNamespace(camera_id="cam_corridor", name="Corridor", location="", site="s")}
    rt = SimpleNamespace(cameras=cams, latest_jpeg={}, frame_cond=threading.Condition(), finished=True, running=False,
                         stop_flag=threading.Event(), sim_time=sim_time, metrics={"fps": {}, "frames": {}},
                         latest_ts={}, latest_frame_idx={}, mode="replay")
    return TestClient(create_app(ctx, runtime=rt, start_live=False))


def test_cameras_carry_the_session_for_the_footage_time(tmp_path):
    client = _client(tmp_path, monday(9, 20).timestamp())
    rows = {c["camera_id"]: c for c in client.get("/api/cameras").json()}
    assert rows["cam_cr1"]["session"]["label"] == "CS-15E CS101" and rows["cam_cr1"]["room"] == "CR1"
    assert rows["cam_corridor"]["session"] is None and rows["cam_corridor"]["room_kind"] == "corridor"


def test_timetable_endpoints(tmp_path):
    client = _client(tmp_path, monday(10, 5).timestamp())
    body = client.get("/api/timetable").json()
    assert body["configured"] and body["sections"] == ["CS-15E", "CS-15F"] and body["problems"] == []
    now = client.get("/api/timetable/now").json()
    assert now["sessions"]["cam_cr1"]["session"]["section"] == "CS-15F"
    hit = client.get("/api/timetable/at", params={"camera_id": "cam_cr1", "ts": monday(9, 5).timestamp()}).json()
    assert hit["session"]["section"] == "CS-15E"
    found = client.get("/api/timetable/find", params={"section": "CS-15E", "first_date": "2026-11-16", "last_date": "2026-11-27"}).json()
    assert found["matches"][0]["cameras"] == ["cam_cr1"] and len(found["matches"][0]["windows"]) == 2
    assert client.get("/api/timetable/find", params={"day": "funday"}).status_code == 400
    assert client.get("/api/timetable/at", params={"camera_id": "nope", "ts": 1}).status_code == 404


def test_site_without_a_timetable_says_so(tmp_path):
    ctx = make_ctx(tmp_path)
    rt = SimpleNamespace(cameras={}, latest_jpeg={}, frame_cond=threading.Condition(), finished=True, running=False,
                         stop_flag=threading.Event(), sim_time=None, metrics={"fps": {}, "frames": {}},
                         latest_ts={}, latest_frame_idx={}, mode="replay")
    client = TestClient(create_app(ctx, runtime=rt, start_live=False))
    assert client.get("/api/timetable").json()["configured"] is False
    assert client.get("/api/timetable/now").status_code == 404


def test_each_semester_has_its_own_rooms_sections_and_teachers(tmp_path):
    """A new semester is a new timetable file with its own dates: the same room holds another course
    with another teacher, and each class is read from the semester that covers its date."""
    from datetime import date, datetime
    from zoneinfo import ZoneInfo

    from parallax.core.config import TimetableConfig
    from parallax.core.timetable import load_site_timetable

    fall = write(tmp_path, "fall.csv", "room,weekday,start,end,section,course_code,teacher\nCR1,Mon,09:00,10:00,CS-15E,CS101,Dr A\n")
    spring = write(tmp_path, "spring.csv", "room,weekday,start,end,section,course_code,teacher\nCR1,Mon,09:00,10:00,CS-16A,CS202,Dr B\n"
                                           "CR2,Tue,11:00,12:00,CS-15E,CS250,Dr A\n")
    rooms = write(tmp_path, "rooms.csv", "camera_id,room,kind\ncam1,CR1,classroom\ncam2,CR2,classroom\n")
    cfg = TimetableConfig(rooms_file=str(rooms), semesters=[
        {"name": "Spring 2027", "start": "2027-02-01", "end": "2027-06-15", "timetable_file": str(spring)},
        {"name": "Fall 2026", "start": "2026-09-07", "end": "2027-01-15", "timetable_file": str(fall)},
    ])
    assert cfg.configured
    tt = load_site_timetable(cfg)
    z = ZoneInfo("Asia/Karachi")
    in_fall = datetime(2026, 12, 7, 9, 30, tzinfo=z).timestamp()  # a Monday
    in_spring = datetime(2027, 3, 1, 9, 30, tzinfo=z).timestamp()  # a Monday
    between = datetime(2027, 1, 25, 9, 30, tzinfo=z).timestamp()  # a Monday in the break
    a, b = tt.session_for_camera("cam1", in_fall), tt.session_for_camera("cam1", in_spring)
    assert (a.course_code, a.teacher, a.semester) == ("CS101", "Dr A", "Fall 2026")
    assert (b.course_code, b.teacher, b.semester) == ("CS202", "Dr B", "Spring 2027")
    assert tt.session_for_camera("cam1", between) is None
    # A weekly slot occurs only on dates inside its semester.
    slot = next(s for s in tt.slots if s.course_code == "CS101")
    days = tt.occurrences(slot, datetime(2027, 1, 1, tzinfo=z), datetime(2027, 3, 1, tzinfo=z))
    assert [datetime.fromtimestamp(x, z).date() for x, _ in days] == [date(2027, 1, 4), date(2027, 1, 11)]
    assert tt.check() == [], "the same room in two semesters is not a clash"


def test_overlapping_semesters_are_refused(tmp_path):
    from parallax.core.config import TimetableConfig
    from parallax.core.timetable import load_site_timetable

    f = write(tmp_path, "t.csv", "room,weekday,start,end,section,course_code\nCR1,Mon,09:00,10:00,A,X\n")
    cfg = TimetableConfig(semesters=[{"name": "One", "start": "2026-09-01", "end": "2027-01-31", "timetable_file": str(f)},
                                     {"name": "Two", "start": "2027-01-15", "end": "2027-06-01", "timetable_file": str(f)}])
    with pytest.raises(TimetableError, match="overlap"):
        load_site_timetable(cfg)
