"""Teacher names linked to person ids (DEC-13): a person labelled teacher again and again in one
teacher's classes takes that teacher's name, a fragment or a person with too little evidence does
not, a rejected link is never inferred again, and a search by name, even misspelt, finds the person.
All records are synthetic; no footage is involved."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from parallax.analytics import campus, teachers
from parallax.core.config import Settings
from parallax.core.context import Context

TZ = ZoneInfo("Asia/Karachi")
MON = datetime(2026, 12, 7, 9, 0, tzinfo=TZ).timestamp()  # CR1, Dr. Muhammad Moazam Fraz
TUE = datetime(2026, 12, 8, 9, 0, tzinfo=TZ).timestamp()  # CR1, Ms. Ayesha Kanwal


def _ctx(tmp_path) -> Context:
    tt = tmp_path / "t.csv"
    tt.write_text("room,weekday,start,end,section,course_code,teacher\n"
                  "CR1,Mon,09:00,10:00,BSDS-5A,DS-301,Dr. Muhammad Moazam Fraz\n"
                  "CR1,Tue,09:00,10:00,BSDS-5A,DS-302,Ms. Ayesha Kanwal\n")
    rooms = tmp_path / "r.csv"
    rooms.write_text("camera_id,room,kind\ncr01,CR1,classroom\n")
    s = Settings(site="campus_test", data_class="campus", strict_models=False,
                 timetable={"semesters": [{"name": "Fall 2026", "start": "2026-09-07", "end": "2027-01-31", "timetable_file": str(tt)}],
                            "rooms_file": str(rooms)},
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    ctx = Context.from_settings(s)
    for start in (MON, TUE):
        tid = f"cr01:1:{int(start)}"
        ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cr01", "start_ts": start, "end_ts": start + 3600, "global_id": "P7"},
                      camera_id="cr01", ts=start, global_id="P7")
    return ctx


def _labels(ctx, start, person, n, role="teacher"):
    for k in range(n):
        campus.record_behaviour(ctx, "cr01", start + 120 * (k + 1), person, role, "standing")


def test_names_match_across_titles_and_small_misspellings():
    assert teachers.name_matches("Dr. Mozam", "Dr. Muhammad Moazam Fraz")
    assert teachers.name_matches("moazam fraz", "Dr. Muhammad Moazam Fraz")
    assert not teachers.name_matches("Dr. Ayesha", "Dr. Muhammad Moazam Fraz")
    assert not teachers.name_matches("a woman in a white shirt", "Dr. Muhammad Moazam Fraz")


def test_a_person_labelled_teacher_in_one_teachers_classes_takes_that_name(tmp_path):
    ctx = _ctx(tmp_path)
    _labels(ctx, MON, "P3", 6)            # P3 teaches Monday's class
    _labels(ctx, MON, "P9", 1)            # one stray teacher label on a student
    _labels(ctx, TUE, "P4", 2)            # too little evidence on Tuesday
    _labels(ctx, TUE, "tracklet:cr01:9:9", 5)  # a fragment is never named
    out = teachers.infer_links(ctx)
    assert out["linked"] == 1
    assert teachers.names_by_person(ctx) == {"P3": "Dr. Muhammad Moazam Fraz"}
    link = teachers.links(ctx, "P3")[0]
    assert link["status"] == "inferred" and link["teacher_labels"] == 6 and link["classes"][0]["room"] == "CR1"


def test_a_rejected_link_is_not_inferred_again_and_only_timetable_teachers_can_be_named(tmp_path):
    ctx = _ctx(tmp_path)
    _labels(ctx, MON, "P3", 6)
    teachers.infer_links(ctx)
    teachers.review(ctx, "P3", "Dr. Muhammad Moazam Fraz", "rejected")
    teachers.infer_links(ctx)
    assert teachers.names_by_person(ctx) == {}
    with pytest.raises(ValueError):
        teachers.review(ctx, "P5", "A Student", "confirmed")
    assert [r["payload"]["status"] for r in ctx.log.records(kind="teacher_link_reviewed")] == ["rejected"]


def test_search_by_a_teachers_name_finds_the_linked_person(tmp_path):
    from parallax.modules.search.module import SearchModule

    ctx = _ctx(tmp_path)
    search = SearchModule()
    search.load(ctx)
    unlinked = search.search("Dr. Mozam")
    assert unlinked["results"] == [] and "not linked" in unlinked["name_match"]["note"]
    _labels(ctx, MON, "P7", 6)
    teachers.infer_links(ctx)
    found = search.search("Dr. Mozam")
    assert [r["global_id"] for r in found["results"]] == ["P7"]
    assert found["results"][0]["name"] == "Dr. Muhammad Moazam Fraz" and len(found["results"][0]["other_sightings"]) == 1
    assert ctx.log.records(kind="name_search")


def test_the_agent_finds_a_linked_teachers_trajectory_by_name(tmp_path):
    from parallax.modules.reid.module import ReIDModule

    ctx = _ctx(tmp_path)
    _labels(ctx, MON, "P7", 6)
    teachers.infer_links(ctx)
    m = ReIDModule()
    m.load(ctx)
    out = m.tool_where_else("Dr. Mozam")
    assert out["result"]["global_id"] == "P7" and out["result"]["person"].startswith("Dr. Muhammad Moazam Fraz (P7)")
    assert out["claims"][0]["text"].startswith("Dr. Muhammad Moazam Fraz (P7) was seen 2 times")
