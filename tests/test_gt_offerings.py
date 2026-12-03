"""Task T4: teachers are joined to the right sections, clashes are found, and Friday times are kept."""

from __future__ import annotations

import openpyxl
import pytest

from parallax.pipelines.gt.offerings import build_offerings, clashes, teacher_lines


def grid(ws, start, header):
    ws.cell(start, 1, header)
    for j, d in enumerate(["TIME / DAYS", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]):
        ws.cell(start + 1, 1 + j, d)
    for i, t in enumerate(["0900-0950", "1000-1050", "1100-1150", "1200-1250", "1300-1350", "1400-1450"]):
        ws.cell(start + 2 + i, 1, t)
    return start + 2


@pytest.fixture()
def workbook(tmp_path):
    wb = openpyxl.Workbook()
    wb.active.title = "System Audit"
    ws = wb.create_sheet("2K26-CS16")
    r = grid(ws, 1, "Schedule for 1st Semester of 2K26-BSCS-A - Fall 2026 (CR-01-UG Block)")
    ws.cell(r, 2, "Programming")
    ws.cell(r + 4, 2, "Lunch + Prayer Break")
    ws.cell(r + 5, 6, "Calculus")
    ws.cell(r + 5, 7, "1430-1515")
    r = grid(ws, 12, "Schedule for 1st Semester of 2K26-BSCS-B - Fall 2026 (CR-02-UG Block)")
    ws.cell(r, 2, "Programming")
    ws.cell(r + 1, 3, "Calculus")
    for c, v in enumerate(["Code", "Subject", "Dept", "Instructor Name"], 1):
        ws.cell(22, c, v)
    ws.cell(23, 1, "CS-110"), ws.cell(23, 2, "Programming"), ws.cell(23, 4, "Teacher One (A)\nTeacher Two (B )")
    ws.cell(24, 1, "MATH-101"), ws.cell(24, 2, "Calculus"), ws.cell(24, 4, "Teacher Three")
    p = tmp_path / "tt.xlsx"
    wb.save(p)
    return p


def test_each_section_gets_its_own_teacher(workbook):
    off = build_offerings(workbook)
    got = {(r["section"], r["course_code"], r["weekday"]): (r["room"], r["start"], r["end"], r["teacher"]) for r in off.rows}
    assert got[("2K26-BSCS-A", "CS-110", "Mon")] == ("CR1", "09:00", "09:50", "Teacher One")
    assert got[("2K26-BSCS-B", "CS-110", "Mon")] == ("CR2", "09:00", "09:50", "Teacher Two")
    assert got[("2K26-BSCS-A", "MATH-101", "Fri")] == ("CR1", "14:30", "15:15", "Teacher Three"), "Friday afternoon times"
    assert got[("2K26-BSCS-B", "MATH-101", "Tue")][3] == "Teacher Three", "a name without letters takes every section"
    assert not off.problems and clashes(off.rows) == []


def test_clashes_are_reported():
    base = {"room": "CR1", "weekday": "Mon", "start": "09:00", "end": "09:50"}
    assert clashes([{**base, "section": "A"}, {**base, "section": "B", "start": "09:30", "end": "10:20"}])
    assert not clashes([{**base, "section": "A"}, {**base, "section": "B", "start": "10:00", "end": "10:50"}])


def test_teacher_cell_forms():
    assert teacher_lines("Dr. X (AB)\nMs. Y (C )") == [("Dr. X", {"A", "B"}), ("Ms. Y", {"C"})]
    assert teacher_lines("Dr. Z") == [("Dr. Z", set())]
    assert teacher_lines(None) == []
