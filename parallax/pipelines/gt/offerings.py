"""Offering table for CR1 to CR7: who teaches which course to which section, where and when (task T4).

The only output of the project that holds teacher names (docs/gt/BUILD_SPEC.md hard rule 5). It is written to a
git ignored file and is used later to show a teacher's name from the role "faculty", the room and the time, so no
annotator ever types a name. The everyday timetable importer (parallax/pipelines/data/timetable_import.py) still
never reads names; this module reuses its grid reading and adds the teacher column.

Teacher cells hold one line per teacher, optionally followed by the section letters they take, such as
"Name (AB)". A line without letters applies to every section of the course.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from parallax.pipelines.data.timetable_import import DAYS, ImportResult, parse_sheet, undergraduate_rooms

COLUMNS = ["room", "weekday", "start", "end", "section", "course_code", "course_title", "teacher"]
LETTERS = re.compile(r"^(?P<name>.*?)\s*\(\s*(?P<letters>[A-Z](?:[ ,&+/]*[A-Z])*)\s*\)\s*$")


@dataclass
class Offerings:
    rows: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def teacher_lines(cell: object) -> list[tuple[str, set[str]]]:
    """(teacher, section letters) per line of a teacher cell. An empty set means every section."""
    out = []
    for line in str(cell or "").replace("\r", "").split("\n"):
        line = line.strip().strip(",;")
        if not line:
            continue
        m = LETTERS.match(line)
        if m and m.group("name").strip():
            out.append((m.group("name").strip(), set(re.findall(r"[A-Z]", m.group("letters")))))
        else:
            out.append((line, set()))
    return out


def teacher_table(ws) -> dict[str, list[tuple[str, set[str]]]]:
    """Course code to its teacher lines, from the Code table of one sheet (columns Code and Instructor Name)."""
    for r in range(1, ws.max_row + 1):
        if str(ws.cell(r, 1).value or "").strip() == "Code" and str(ws.cell(r, 2).value or "").strip() == "Subject":
            header = {str(ws.cell(r, c).value or "").strip().lower(): c for c in range(1, 10)}
            col = header.get("instructor name")
            if not col:
                return {}
            out: dict[str, list[tuple[str, set[str]]]] = {}
            k = r + 1
            while k <= ws.max_row and ws.cell(k, 2).value:
                code = str(ws.cell(k, 1).value or "").strip()
                if code:
                    out[code] = teacher_lines(ws.cell(k, col).value)
                k += 1
            return out
    return {}


def section_letter(section: str) -> str:
    tail = section.rsplit("-", 1)[-1]
    return tail if len(tail) == 1 and tail.isalpha() else ""


def teachers_for(lines: list[tuple[str, set[str]]], section: str) -> list[str]:
    letter = section_letter(section)
    named = [name for name, letters in lines if letter and letter in letters]
    if named:
        return named
    return [name for name, letters in lines if not letters]


def build_offerings(workbook: str | Path) -> Offerings:
    import openpyxl

    wb = openpyxl.load_workbook(workbook, data_only=True)
    out = Offerings()
    missing: set[tuple[str, str]] = set()
    for ws in wb.worksheets:
        if ws.title.strip().lower() == "system audit":
            continue
        res = ImportResult()
        parse_sheet(ws, undergraduate_rooms(1, 7), res)
        out.problems.extend(p for p in res.problems if "header not understood" in p)
        table = teacher_table(ws)
        for row in res.rows:
            names = teachers_for(table.get(row["course_code"], []), row["section"])
            if not names:
                missing.add((row["section"], row["course_code"]))
            out.rows.append({**row, "teacher": "; ".join(names)})
    out.rows.sort(key=lambda r: (DAYS.index(r["weekday"]), r["start"], r["room"], r["section"]))
    if missing:
        out.problems.append(f"{len(missing)} section and course pairs have no teacher in their sheet's table: "
                            + ", ".join(f"{s} {c}" for s, c in sorted(missing)[:6]))
    return out


def clashes(rows: list[dict]) -> list[str]:
    """Two sections in the same room at an overlapping time."""
    out = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a["room"] == b["room"] and a["weekday"] == b["weekday"] and a["section"] != b["section"] and a["start"] < b["end"] and b["start"] < a["end"]:
                out.append(f"{a['room']} {a['weekday']} {a['start']}: {a['section']} and {b['section']}")
    return out
