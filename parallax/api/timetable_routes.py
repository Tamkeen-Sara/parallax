"""Timetable endpoints: browse the timetable, ask what is on at a camera at a moment, and find the cameras and time
windows for a class. The timetable is read from the site's CSV files once, and a bad file is reported to the caller
instead of being hidden."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException

from parallax.core.context import Context
from parallax.core.timetable import WEEKDAYS, Timetable, TimetableError, load_timetable


def load_for(ctx: Context) -> tuple[Optional[Timetable], Optional[str]]:
    if ctx is None:
        return None, None
    cfg = ctx.settings.timetable
    if not cfg.timetable_file:
        return None, None
    try:
        return load_timetable(cfg.timetable_file, cfg.rooms_file, cfg.timezone), None
    except (TimetableError, OSError) as e:
        ctx.log.append("timetable_load_failed", "api", {"error": str(e)})
        return None, str(e)


def timetable_router(ctx: Context, sim_time) -> APIRouter:
    """`sim_time` is a function returning the current footage time as unix seconds, or None before playback starts."""
    r = APIRouter(prefix="/api/timetable", tags=["timetable"])
    tt, error = load_for(ctx)

    def need() -> Timetable:
        if tt is None:
            raise HTTPException(404, error or "this site has no timetable file configured")
        return tt

    @r.get("")
    def overview() -> dict[str, Any]:
        if tt is None:
            return {"configured": False, "error": error}
        return {
            "configured": True, "timezone": tt.tz, "sections": tt.sections(), "rooms": tt.rooms.rooms(),
            "cameras": tt.rooms.camera_room, "slots": [s.to_dict() for s in tt.slots],
            "problems": tt.check(), "ignored_columns": tt.ignored_columns,
        }

    @r.get("/now")
    def now() -> dict[str, Any]:
        """The session at every camera at the current footage time."""
        t = need()
        ts = sim_time()
        if ts is None:
            return {"ts": None, "sessions": {}}
        out = {}
        for cam, room in t.rooms.camera_room.items():
            s = t.session_at(room, t.local(ts))
            out[cam] = {"room": room, "session": s.to_dict() if s else None}
        return {"ts": ts, "local": t.local(ts).isoformat(), "sessions": out}

    @r.get("/at")
    def at(camera_id: str, ts: float) -> dict[str, Any]:
        t = need()
        room = t.rooms.room_of(camera_id)
        if room is None:
            raise HTTPException(404, f"camera {camera_id} is not mapped to a room")
        s = t.session_for_camera(camera_id, ts)
        return {"camera_id": camera_id, "room": room, "local": t.local(ts).isoformat(), "session": s.to_dict() if s else None}

    @r.get("/find")
    def find(section: Optional[str] = None, course_code: Optional[str] = None, room: Optional[str] = None,
             day: Optional[str] = None, first_date: Optional[str] = None, last_date: Optional[str] = None) -> dict[str, Any]:
        """Slots that match, with the cameras that watch them and, when a date range is given, every dated window.
        Dates are YYYY-MM-DD in the timetable's time zone."""
        t = need()
        wd = WEEKDAYS.index(day.lower()[:3]) if day and day.lower()[:3] in WEEKDAYS else None
        if day and wd is None:
            raise HTTPException(400, f"unknown weekday '{day}'")
        slots = t.slots_where(room=room, weekday=wd, section=section, course_code=course_code)
        z = ZoneInfo(t.tz)
        first = last = None
        try:
            first = datetime.fromisoformat(first_date).replace(tzinfo=z) if first_date else None
            last = datetime.fromisoformat(last_date).replace(tzinfo=z) if last_date else None
        except ValueError as e:
            raise HTTPException(400, f"dates must be YYYY-MM-DD: {e}") from e
        rows = []
        for s in slots:
            row = s.to_dict() | {"cameras": t.rooms.cameras_in(s.room)}
            if first and last:
                row["windows"] = [{"start": a, "end": b} for a, b in t.occurrences(s, first, last)]
            rows.append(row)
        return {"matches": rows}

    return r
