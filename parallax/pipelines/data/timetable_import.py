"""Read the university timetable workbook into the timetable CSV that the platform uses.

The workbook has one sheet per programme and intake year. A sheet holds several stacked blocks, one per section.
Each block starts with a line such as "Schedule for 3rd Semester of 2K25-BSCS-A - Fall 2026 - (CR-24-Acad Block)",
which gives the section and its home room, followed by a grid of weekdays by hourly slots. A cell holds the course
name and, only when the class is held away from the home room, the room in brackets. Each sheet also has a table
of course codes and subjects below the grids.

Only the course code and subject columns of that table are read. The instructor and lab engineer columns are never
read, so no teacher name can reach the platform. Only rooms named in `rooms` are kept, because the cameras cover a
few rooms and the rest of the workbook is not footage we have.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from parallax.core.timetable import TIMETABLE_COLUMNS

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
SLOT_RE = re.compile(r"^\s*(\d{2})(\d{2})\s*-\s*(\d{2})(\d{2})\s*$")
HEADER_RE = re.compile(r"Schedule for .*? of\s+(\S+?)\s*-\s*Fall\s*\d{4}(?:\s*-?\s*\(([^()]+)\))?\s*$")
SKIP_WORDS = ("makeup slot", "library period", "lunch", "prayer break")
# Sessions that are on the timetable but are not taught courses, so the code table has no row for them.
NON_COURSE_CODES = {"student advisory session": "ADVISORY"}
MAX_GAP_MIN = 15  # slots are 50 minutes with a 10 minute break, so they join into one class


@dataclass
class ImportResult:
    rows: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    skipped_rooms: dict[str, int] = field(default_factory=dict)
    sheets: int = 0
    unplaced_sessions: int = 0
    blocks: int = 0


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\(lab\)", "", text, flags=re.I)).strip().lower()


def _clock(h: str, m: str) -> str:
    return f"{int(h):02d}:{int(m):02d}"


def _minutes(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def read_code_table(ws) -> dict[str, tuple[str, str]]:
    """Subject to (code, subject as written), from columns A and B only."""
    out: dict[str, tuple[str, str]] = {}
    for r in range(1, ws.max_row + 1):
        if str(ws.cell(r, 1).value or "").strip() == "Code" and str(ws.cell(r, 2).value or "").strip() == "Subject":
            k = r + 1
            while k <= ws.max_row and ws.cell(k, 2).value:
                code, subject = str(ws.cell(k, 1).value or "").strip(), str(ws.cell(k, 2).value).strip()
                if code:
                    out[_norm(subject)] = (code, subject)
                k += 1
            break
    return out


def _cell(text: object) -> Optional[tuple[str, bool, Optional[str]]]:
    """(course name, is a lab, room in brackets or None), or None when the cell is not a class."""
    if not isinstance(text, str) or not text.strip():
        return None
    low = text.lower()
    if any(w in low for w in SKIP_WORDS):
        return None
    lines = [ln.strip() for ln in text.replace("\r", "").split("\n") if ln.strip()]
    room = None
    if lines and re.fullmatch(r"\([^()]+\)", lines[-1]):
        room = lines.pop()[1:-1].strip()
    name = " ".join(lines)
    return name, bool(re.search(r"\(lab\)", name, re.I)), room


def parse_sheet(ws, rooms: dict[str, str], res: ImportResult) -> None:
    codes = read_code_table(ws)
    res.sheets += 1
    if not codes:
        res.problems.append(f"sheet {ws.title.strip()}: no course code table found; codes fall back to the subject name")
    section = home = None
    lunch_seen = False
    pending: list[dict] = []
    roomless: set[str] = set()
    last_row = ws.max_row
    for r in range(1, last_row + 1):
        first = str(ws.cell(r, 1).value or "").strip()
        m = HEADER_RE.match(first) if first.startswith("Schedule for") else None
        if first.startswith("Schedule for") and not m:
            res.problems.append(f"sheet {ws.title.strip()} row {r}: header not understood, block skipped: {first[:80]}")
            section = None
            continue
        if m:
            section, home, lunch_seen = m.group(1), (m.group(2) or "").strip() or None, False
            res.blocks += 1
            continue
        if first == "Code":
            section = None
            continue
        if section is None:
            continue
        if "lunch" in str(ws.cell(r, 2).value or "").lower():
            lunch_seen = True
            continue
        slot = SLOT_RE.match(first)
        if not slot:
            continue
        times = {d: (_clock(slot.group(1), slot.group(2)), _clock(slot.group(3), slot.group(4))) for d in range(5)}
        friday = SLOT_RE.match(str(ws.cell(r, 7).value or ""))
        if friday and lunch_seen:  # Friday afternoon runs to a different clock, given beside the grid
            times[4] = (_clock(friday.group(1), friday.group(2)), _clock(friday.group(3), friday.group(4)))
        for d in range(5):
            c = _cell(ws.cell(r, 2 + d).value)
            if c is None:
                continue
            name, is_lab, room = c
            if room is None and _norm(name) in NON_COURSE_CODES:
                res.unplaced_sessions += 1  # an advisory session has no room of its own, so it is not put in the home room
                continue
            where = room or home
            if where is None:
                roomless.add(f"{ws.title.strip()} {section}")
                continue
            short = rooms.get(where)
            if short is None:
                res.skipped_rooms[where] = res.skipped_rooms.get(where, 0) + 1
                continue
            code, subject = codes.get(_norm(name), (None, None))
            if code is None and _norm(name) in NON_COURSE_CODES:
                code, subject = NON_COURSE_CODES[_norm(name)], name
            if code is None:
                res.problems.append(f"sheet {ws.title.strip()} section {section}: no course code for '{name}'")
                code, subject = _norm(name).upper().replace(" ", "-")[:16], name
            pending.append({"room": short, "weekday": DAYS[d], "start": times[d][0], "end": times[d][1], "section": section,
                            "course_code": code, "course_title": subject + (" (Lab)" if is_lab else "")})
    if roomless:
        res.problems.append(f"no room is known for classes in {len(roomless)} section block(s), so they are left out: " + ", ".join(sorted(roomless)[:4]) + (" ..." if len(roomless) > 4 else ""))
    res.rows.extend(_merge(pending))


def _merge(rows: list[dict]) -> list[dict]:
    """Join back to back slots of the same class, for example a three hour lab, into one row."""
    key = lambda x: (x["section"], x["room"], x["weekday"], x["course_code"], x["course_title"], _minutes(x["start"]))  # noqa: E731
    out: list[dict] = []
    for x in sorted(rows, key=key):
        p = out[-1] if out else None
        same = p and all(p[k] == x[k] for k in ("section", "room", "weekday", "course_code", "course_title"))
        if same and 0 <= _minutes(x["start"]) - _minutes(p["end"]) <= MAX_GAP_MIN:
            p["end"] = x["end"]
        else:
            out.append(dict(x))
    return out


def import_workbook(path: str | Path, rooms: dict[str, str]) -> ImportResult:
    """`rooms` maps a room as the workbook writes it to the short name used on the platform."""
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=False)
    res = ImportResult()
    for ws in wb.worksheets:
        if ws.title.strip().lower() == "system audit":
            continue
        parse_sheet(ws, rooms, res)
    res.rows.sort(key=lambda x: (DAYS.index(x["weekday"]), x["start"], x["room"], x["section"]))
    return res


def write_csv(res: ImportResult, out: str | Path) -> Path:
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TIMETABLE_COLUMNS)
        w.writeheader()
        w.writerows(res.rows)
    return p


def undergraduate_rooms(first: int = 1, last: int = 7) -> dict[str, str]:
    """CR-01-UG Block to CR-07-UG Block as CR1 to CR7."""
    return {f"CR-{n:02d}-UG Block": f"CR{n}" for n in range(first, last + 1)}
