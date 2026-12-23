"""What kind of activity a class is running, which decides how serious a phone in that class is.

A phone out during a lecture is worth a quiet note, during a closed-book quiz or exam it is a
serious alert, and during an open-book activity it is allowed. The footage can suggest that a
written assessment is under way (nearly every student writing with their head down while the
teacher is not presenting), but it cannot tell a closed-book quiz from an open-book one: the papers
look the same. So the mode of a class is set by a person, the teacher or an operator, on the class
page; the footage only suggests it, and the suggestion is never applied on its own.

A mode is stored per class occurrence (room, date and start time from the timetable), written to the
event log with who set it, and read by Module 1 when a phone event is raised.
"""

from __future__ import annotations

from typing import Any, Optional

from parallax.core.sitetime import local

KIND = "class_mode"
MODES = ("lecture", "closed_book", "open_book")
LABELS = {"lecture": "Lecture", "closed_book": "Closed-book quiz or exam", "open_book": "Open-book activity, phones allowed"}

# The severity of a phone event in each mode. None means a phone is allowed and no alert is raised.
PHONE_SEVERITY = {"lecture": "low", "closed_book": "high", "open_book": None}

# A two minute bin looks like a written assessment when at least this share of the students seen
# are writing or have their head down.
ASSESSMENT_SHARE = 0.7
# The suggestion needs this many such bins in the class.
ASSESSMENT_BINS = 3


class ModeError(ValueError):
    """A mode outside the list, or a class the timetable does not have."""


def occurrence_key(room: str, start_ts: float) -> str:
    """The id of one class occurrence: its room and its local start, for example ``CR-3@2026-09-17T09:00``."""
    return f"{room}@{local(start_ts):%Y-%m-%dT%H:%M}"


def get_mode(ctx: Any, room: str, start_ts: float) -> dict[str, Any]:
    """The mode set for a class, or the default (a lecture) with ``set_by`` None."""
    d = ctx.store.get(KIND, occurrence_key(room, start_ts))
    if d:
        return d
    return {"key": occurrence_key(room, start_ts), "room": room, "start": start_ts, "mode": "lecture", "set_by": None, "ts": None}


def set_mode(ctx: Any, room: str, start_ts: float, mode: str, who: str, note: str = "") -> dict[str, Any]:
    if mode not in MODES:
        raise ModeError(f"mode is one of {', '.join(MODES)}")
    import time

    doc = {"key": occurrence_key(room, start_ts), "room": room, "start": float(start_ts), "mode": mode, "set_by": who,
           "ts": time.time(), "note": note}
    ctx.store.put(KIND, doc["key"], doc, ts=float(start_ts))
    ctx.log.append("class_mode_set", who, {"room": room, "start": start_ts, "mode": mode, "note": note})
    return doc


def mode_for_slot(ctx: Any, slot: Any, ts: float) -> dict[str, Any]:
    """The mode of the occurrence of ``slot`` that is running at ``ts``."""
    t = local(ts)
    start = t.replace(hour=slot.start.hour, minute=slot.start.minute, second=0, microsecond=0)
    return get_mode(ctx, slot.room, start.timestamp())


def phone_severity(mode: str) -> Optional[str]:
    return PHONE_SEVERITY.get(mode, "low")


def suggest(series: list[dict[str, Any]], writing_like: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """A suggestion that a written assessment is under way, from the behaviour of the class.

    ``writing_like`` holds, per two minute bin, the students seen and how many were writing or had
    their head down. Returns None when the class does not look like one."""
    hits = [b for b in writing_like if b["seen"] >= 5 and b["writing_or_down"] / b["seen"] >= ASSESSMENT_SHARE]
    if len(hits) < ASSESSMENT_BINS:
        return None
    return {"mode": "closed_book", "bins": len(hits), "from": hits[0]["bin_start"], "to": hits[-1]["bin_start"],
            "reason": (f"In {len(hits)} two minute stretches at least {ASSESSMENT_SHARE:.0%} of the students seen were writing or had "
                       "their head down, which is how a written quiz or exam looks. The footage cannot tell a closed-book quiz from an "
                       "open-book one, so set the mode yourself.")}
