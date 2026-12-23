"""Class timetable and camera to room map.

The timetable says which section has which course in which room at which time. Together with the room map (which
camera watches which room) it answers "what is on in front of this camera at this moment" and "which cameras were
watching section 15E on Monday at 9". It holds course codes, section labels and, when the file has a ``teacher``
column, the instructor named for that section in the university's published timetable (decision DEC-12, v0.6). It never holds student names, and a teacher name belongs to the class only: it is never attached to a
tracked person's pseudonymous id. Any other column the reader does not know is ignored and reported, so a
spreadsheet exported with extra columns cannot leak them into the platform.

Everything here is a pure function of its inputs. Reading the files is separate from the logic, so the logic can be
tested without a site.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
TIMETABLE_COLUMNS = ["room", "weekday", "start", "end", "section", "course_code", "course_title"]
ROOM_COLUMNS = ["camera_id", "room", "kind"]
ROOM_KINDS = {"classroom", "corridor", "entrance"}


class TimetableError(ValueError):
    """The timetable or room file is malformed. The message names the file and the line."""


@dataclass(frozen=True)
class Slot:
    room: str
    weekday: int  # 0 is Monday
    start: time
    end: time
    section: str
    course_code: str
    course_title: str = ""
    teacher: str = ""
    # The semester this slot belongs to and the dates it runs between, inclusive. A slot without
    # dates runs every week, as in a site with a single timetable file.
    semester: str = ""
    valid_from: Optional[date] = None
    valid_to: Optional[date] = None

    def active_on(self, d: date) -> bool:
        return (self.valid_from is None or d >= self.valid_from) and (self.valid_to is None or d <= self.valid_to)

    @property
    def label(self) -> str:
        return f"{self.section} {self.course_code}".strip()

    def to_dict(self) -> dict:
        return {
            "room": self.room, "weekday": WEEKDAYS[self.weekday], "start": self.start.strftime("%H:%M"),
            "end": self.end.strftime("%H:%M"), "section": self.section, "course_code": self.course_code,
            "course_title": self.course_title, "teacher": self.teacher, "label": self.label, "semester": self.semester,
            "valid_from": self.valid_from.isoformat() if self.valid_from else None,
            "valid_to": self.valid_to.isoformat() if self.valid_to else None,
        }

    def contains(self, weekday: int, at: time) -> bool:
        return self.weekday == weekday and self.start <= at < self.end


@dataclass
class RoomMap:
    """Which room each camera watches, and what kind of place it is."""

    camera_room: dict[str, str] = field(default_factory=dict)
    room_kind: dict[str, str] = field(default_factory=dict)

    def room_of(self, camera_id: str) -> Optional[str]:
        return self.camera_room.get(camera_id)

    def cameras_in(self, room: str) -> list[str]:
        return sorted(c for c, r in self.camera_room.items() if r == room)

    def rooms(self) -> list[str]:
        return sorted(set(self.camera_room.values()))


@dataclass
class Timetable:
    slots: list[Slot] = field(default_factory=list)
    rooms: RoomMap = field(default_factory=RoomMap)
    tz: str = "Asia/Karachi"
    ignored_columns: list[str] = field(default_factory=list)

    def local(self, ts: float) -> datetime:
        return datetime.fromtimestamp(ts, ZoneInfo(self.tz))

    def session_at(self, room: str, when: datetime) -> Optional[Slot]:
        """The slot running in a room at a local wall-clock time, or None when the room is empty on the timetable."""
        for s in self.slots:
            if s.room == room and s.active_on(when.date()) and s.contains(when.weekday(), when.time()):
                return s
        return None

    def session_for_camera(self, camera_id: str, ts: float) -> Optional[Slot]:
        room = self.rooms.room_of(camera_id)
        return self.session_at(room, self.local(ts)) if room else None

    def slots_where(self, room: Optional[str] = None, weekday: Optional[int] = None, section: Optional[str] = None,
                    course_code: Optional[str] = None) -> list[Slot]:
        out = [s for s in self.slots
               if (room is None or s.room == room) and (weekday is None or s.weekday == weekday)
               and (section is None or s.section == section) and (course_code is None or s.course_code == course_code)]
        return sorted(out, key=lambda s: (s.weekday, s.start, s.room))

    def sections(self) -> list[str]:
        return sorted({s.section for s in self.slots})

    def window(self, slot: Slot, on: datetime) -> tuple[float, float]:
        """Unix start and end of a slot on the calendar date of `on`, in the timetable's time zone."""
        z = ZoneInfo(self.tz)
        a = datetime.combine(on.date(), slot.start, tzinfo=z)
        b = datetime.combine(on.date(), slot.end, tzinfo=z)
        return a.timestamp(), b.timestamp()

    def occurrences(self, slot: Slot, first_day: datetime, last_day: datetime) -> list[tuple[float, float]]:
        """Every date a weekly slot falls on between two days inclusive, as unix (start, end) pairs."""
        out: list[tuple[float, float]] = []
        day = first_day
        while day.date() <= last_day.date():
            if day.weekday() == slot.weekday and slot.active_on(day.date()):
                out.append(self.window(slot, day))
            day += timedelta(days=1)
        return out

    def check(self) -> list[str]:
        """Problems worth a human look: two sections in one room at the same time, and cameras on unknown rooms."""
        problems: list[str] = []
        for i, a in enumerate(self.slots):
            for b in self.slots[i + 1:]:
                if a.semester == b.semester and a.room == b.room and a.weekday == b.weekday and a.start < b.end and b.start < a.end:
                    problems.append(f"overlap in {a.room} on {WEEKDAYS[a.weekday]}: {a.label} {a.start:%H:%M}-{a.end:%H:%M} and {b.label} {b.start:%H:%M}-{b.end:%H:%M}")
        known = set(self.rooms.rooms())
        for s in self.slots:
            if known and s.room not in known:
                problems.append(f"{s.room} is on the timetable but no camera is mapped to it")
        return sorted(set(problems))


def _read_csv(path: Path, required: list[str]) -> tuple[list[dict[str, str]], list[str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = [(h or "").strip().lower() for h in (reader.fieldnames or [])]
        missing = [c for c in required if c not in header]
        if missing:
            raise TimetableError(f"{path.name}: missing column(s) {', '.join(missing)}; expected {', '.join(required)}")
        reader.fieldnames = header
        rows = []
        for n, row in enumerate(reader, start=2):
            clean = {k: (v or "").strip() for k, v in row.items() if k}
            if not any(clean.values()):
                continue
            clean["_line"] = str(n)
            rows.append(clean)
    return rows, [h for h in header if h and h not in required]


def _weekday(text: str, where: str) -> int:
    key = text.strip().lower()[:3]
    if key not in WEEKDAYS:
        raise TimetableError(f"{where}: weekday '{text}' is not a day name such as Mon or Monday")
    return WEEKDAYS.index(key)


def _clock(text: str, where: str) -> time:
    for fmt in ("%H:%M", "%H.%M", "%I:%M %p", "%I:%M%p"):
        try:
            return datetime.strptime(text.strip(), fmt).time()
        except ValueError:
            continue
    raise TimetableError(f"{where}: time '{text}' is not HH:MM (24 hour) or 9:00 AM")


def load_rooms(path: str | Path) -> RoomMap:
    p = Path(path)
    rows, _ = _read_csv(p, ROOM_COLUMNS)
    rm = RoomMap()
    for r in rows:
        where = f"{p.name} line {r['_line']}"
        cam, room, kind = r["camera_id"], r["room"], (r.get("kind") or "classroom").lower()
        if not cam or not room:
            raise TimetableError(f"{where}: camera_id and room are both required")
        if kind not in ROOM_KINDS:
            raise TimetableError(f"{where}: kind '{kind}' must be one of {', '.join(sorted(ROOM_KINDS))}")
        if cam in rm.camera_room:
            raise TimetableError(f"{where}: camera {cam} is mapped twice")
        rm.camera_room[cam] = room
        rm.room_kind[room] = kind
    return rm


def load_timetable(timetable_csv: str | Path, rooms_csv: Optional[str | Path] = None, tz: str = "Asia/Karachi") -> Timetable:
    p = Path(timetable_csv)
    rows, extra = _read_csv(p, TIMETABLE_COLUMNS[:6])
    ignored = [c for c in extra if c not in ("course_title", "teacher")]
    slots: list[Slot] = []
    for r in rows:
        where = f"{p.name} line {r['_line']}"
        a, b = _clock(r["start"], where), _clock(r["end"], where)
        if b <= a:
            raise TimetableError(f"{where}: end {b:%H:%M} is not after start {a:%H:%M}")
        if not r["room"] or not r["section"] or not r["course_code"]:
            raise TimetableError(f"{where}: room, section and course_code are all required")
        slots.append(Slot(r["room"], _weekday(r["weekday"], where), a, b, r["section"], r["course_code"], r.get("course_title", ""),
                          (r.get("teacher") or "").strip()))
    return Timetable(slots=slots, rooms=load_rooms(rooms_csv) if rooms_csv else RoomMap(), tz=tz, ignored_columns=ignored)


def load_site_timetable(cfg) -> Optional[Timetable]:
    """The timetable of a site's ``timetable`` settings, or None when it has none.

    A site lists one entry per semester (``timetable.semesters``: name, start and end dates and the
    semester's timetable file), so a new semester's timetable, with its own rooms, sections and
    teachers, is added by adding an entry, and each class is read from the semester that covers its
    date. The room map stays one per site, because it describes which room each physical camera
    watches. A site with a single ``timetable_file`` keeps working: its slots run every week."""
    rooms = load_rooms(cfg.rooms_file) if cfg.rooms_file else RoomMap()
    if cfg.semesters:
        ordered = sorted(cfg.semesters, key=lambda s: s.start)
        for a, b in zip(ordered, ordered[1:]):
            if b.start <= a.end:
                raise TimetableError(f"semesters {a.name} and {b.name} overlap ({a.start} to {a.end} and {b.start} to {b.end})")
        slots: list[Slot] = []
        ignored: list[str] = []
        for sem in ordered:
            tt = load_timetable(sem.timetable_file, None, cfg.timezone)
            ignored += [c for c in tt.ignored_columns if c not in ignored]
            slots += [Slot(s.room, s.weekday, s.start, s.end, s.section, s.course_code, s.course_title, s.teacher,
                           sem.name, sem.start, sem.end) for s in tt.slots]
        return Timetable(slots=slots, rooms=rooms, tz=cfg.timezone, ignored_columns=ignored)
    if cfg.timetable_file:
        return load_timetable(cfg.timetable_file, cfg.rooms_file, cfg.timezone)
    return None
