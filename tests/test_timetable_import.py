"""The workbook importer: blocks, rooms, merged labs, Friday timings, and that teacher names never come through."""

from __future__ import annotations

import csv

import openpyxl
import pytest
from typer.testing import CliRunner

from parallax.cli.data_cmd import data_app
from parallax.core.timetable import load_timetable
from parallax.pipelines.data.timetable_import import import_workbook, undergraduate_rooms

HOME = "CR-01-UG Block"


def grid(ws, start, header):
    """Write one section block: header, day row, eight slot rows. Returns the row after the block."""
    ws.cell(start, 1, header)
    for j, d in enumerate(["TIME / DAYS", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]):
        ws.cell(start + 1, 1 + j, d)
    times = ["0900-0950", "1000-1050", "1100-1150", "1200-1250", "1300-1350", "1400-1450", "1500-1550", "1600-1650"]
    for i, t in enumerate(times):
        ws.cell(start + 2 + i, 1, t)
    return start + 2


@pytest.fixture()
def workbook(tmp_path):
    wb = openpyxl.Workbook()
    wb.active.title = "System Audit"
    ws = wb.create_sheet("2K26-CS16")
    r = grid(ws, 1, f"Schedule for 1st Semester of 2K26-BSCS-A - Fall 2026 - ({HOME})")
    ws.cell(r, 2, "Programming")                                   # Monday 09:00, home room
    ws.cell(r + 1, 2, "Programming Lab (Lab)\n(CL-12-Acad Block)")  # a lab in a room with no camera
    for i in (1, 2, 3):                                            # a three hour class on Tuesday
        ws.cell(r + i, 3, "Calculus")
    ws.cell(r + 4, 2, "Lunch + Prayer Break")
    ws.cell(r + 4, 7, "Friday's Timings (After Prayer Break)")
    ws.cell(r + 5, 6, "Calculus\n(CR-03-UG Block)")                # Friday afternoon, a different room
    ws.cell(r + 5, 7, "1430-1515")
    ws.cell(r, 4, "Makeup Slot/Library Period")
    ws.cell(r, 5, "Student Advisory Session")                       # no room of its own
    ws.cell(12, 1, "Schedule for something nobody expected")      # a header the importer does not understand
    ws.cell(20, 1, "Code"), ws.cell(20, 2, "Subject"), ws.cell(20, 3, "Dept"), ws.cell(20, 4, "Instructor Name")
    ws.cell(21, 1, "CS-110"), ws.cell(21, 2, "Programming"), ws.cell(21, 4, "Dr Secret Teacher")
    ws.cell(22, 1, "MATH-101"), ws.cell(22, 2, "Calculus"), ws.cell(22, 4, "Ms Other Teacher")
    p = tmp_path / "tt.xlsx"
    wb.save(p)
    return p


def test_import_reads_blocks_codes_rooms_and_times(workbook):
    res = import_workbook(workbook, undergraduate_rooms())
    by = {(r["weekday"], r["start"]): r for r in res.rows}
    assert by[("Mon", "09:00")] | {} == {**by[("Mon", "09:00")], "room": "CR1", "section": "2K26-BSCS-A", "course_code": "CS-110", "end": "09:50"}
    assert by[("Tue", "10:00")]["end"] == "12:50", "three back to back hours join into one class"
    fri = by[("Fri", "14:30")]
    assert (fri["end"], fri["room"], fri["course_code"]) == ("15:15", "CR3", "MATH-101"), "Friday afternoon uses its own clock and the room in the cell"
    assert all(r["course_title"] != "Programming Lab (Lab)" for r in res.rows), "a lab in a room without a camera is skipped"
    assert res.skipped_rooms == {"CL-12-Acad Block": 1}
    assert res.unplaced_sessions == 1 and not any("ADVISORY" in r["course_code"] for r in res.rows)
    assert any("header not understood" in p for p in res.problems), "an unreadable block is reported, never dropped silently"


def test_teacher_names_never_reach_the_output(workbook, tmp_path):
    res = import_workbook(workbook, undergraduate_rooms())
    out = tmp_path / "out.csv"
    r = CliRunner().invoke(data_app, ["timetable-import", "--xlsx", str(workbook), "--out", str(out)])
    assert r.exit_code == 0, r.output
    text = out.read_text(encoding="utf-8")
    assert "Teacher" not in text and "Secret" not in text and "Instructor" not in text
    assert [h for h in next(csv.reader(open(out, encoding="utf-8")))] == ["room", "weekday", "start", "end", "section", "course_code", "course_title"]
    assert load_timetable(out).check() == [] and len(res.rows) > 0
