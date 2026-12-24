"""The campus analytics set (Phase A P2), built now on the ground truth label names and tested with
synthetic records, so Phase B only has to connect campus data.

The inputs are four kinds of stored records, written through the ``record_*`` functions below,
which accept only the label values of ``parallax/pipelines/gt/labels.py`` (the annotator guide):

* ``behaviour``: one person at one moment on one camera: role (student or teacher), posture,
  activity (students) or teacher activity (teachers), and the objects with them (bag, backpack,
  laptop). Written by annotation now and by the behaviour models in Phase B.
* ``scene_state``: what a room looks like at one moment: room state, lighting and image quality.
* ``passage``: a person entering or leaving through a camera's view, with the direction.
* ``notable``: an unusual event a person or model marked, with its family.

Class based analytics read the site timetable (``timetable.semesters`` or ``timetable.timetable_file``) and its room map, so
"a class" is one occurrence of a timetable slot on one date in the cameras of its room. People are
pseudonymous ids throughout; roll numbers are never involved. No analytic infers emotion,
attention or intent: "heads down" and "phone out" are the visible activity labels of the guide,
counted, and nothing more is read into them.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable, Optional

from parallax.analytics import public
from parallax.core.sitetime import local
from parallax.core.timetable import Timetable, load_site_timetable
from parallax.pipelines.gt.labels import (
    ACTIVITY,
    COLOURS,
    FACE_COVERING,
    HEAD_COVERING,
    LIGHTING,
    LOWER_GARMENT,
    NOTABLE_FAMILY,
    OBJECT_CLASS,
    OUTER_LAYER,
    POSTURE,
    QUALITY,
    ROOM_STATE,
    TEACHER_ACTIVITY,
    UPPER_GARMENT,
)

ROLES = ("student", "teacher")
DIRECTIONS = ("in", "out")
PRODUCERS = ("human", "model", "rule", "synthetic")  # synthetic: parallax.demo.classes, never a result
LIMIT = public.LIMIT
# The clothing attributes recognition quality is sliced by. Attire is an evaluation slice and a
# search attribute only; it never feeds an alert rule.
ATTIRE_KEYS = ("upper_type", "lower_type", "outer_layer", "head_covering", "face_covering")
# The ground truth vocabulary of each attire field a behaviour record may carry.
ATTIRE_VOCAB = {"upper_type": UPPER_GARMENT, "upper_colour": COLOURS, "lower_type": LOWER_GARMENT, "lower_colour": COLOURS,
                "outer_layer": OUTER_LAYER, "head_covering": HEAD_COVERING, "face_covering": FACE_COVERING}

CAMPUS_TRUTH = "The frozen manual campus ground truth (docs/gt) in Phase B; until then this is computed from the records as given"

CATALOGUE: dict[str, dict[str, str]] = {
    "attendance": {"title": "Attendance against the timetable", "unit": "people",
                   "source": "People seen on the cameras of the class room during each timetabled class (tracklets, behaviour and passage records)",
                   "ground_truth": "Entry and exit sheets and the two minute head counts of the ground truth sprint (Phase B)"},
    "punctuality": {"title": "Late arrivals and early exits", "unit": "people",
                    "source": "First and last sighting of each person in the room against the class start and end",
                    "ground_truth": "Entry and exit sheets with on-screen clock times (Phase B)"},
    "phones_and_heads_down": {"title": "Phones out and heads down over a class", "unit": "people per time bin",
                              "source": "Student behaviour records with activity using_phone or head_down, per time bin",
                              "ground_truth": "The two minute sheet counts of phones visible and heads down (Phase B)"},
    "activity_mix": {"title": "Activity mix per person", "unit": "share of samples",
                     "source": "Behaviour records per pseudonymous person", "ground_truth": CAMPUS_TRUTH},
    "teacher_activity": {"title": "Teacher activity over a class", "unit": "share of samples",
                         "source": "Teacher behaviour records during each class", "ground_truth": CAMPUS_TRUTH},
    "room_state": {"title": "Room state over the day", "unit": "seconds",
                   "source": "Scene state records per camera, compared with what the timetable schedules",
                   "ground_truth": "The scene tag of each ground truth clip (Phase B)"},
    "object_share": {"title": "Laptop and bag share", "unit": "share of students",
                     "source": "Objects on student behaviour records during each class", "ground_truth": CAMPUS_TRUTH},
    "corridor_flows": {"title": "Corridor flows", "unit": "passages",
                       "source": "Passage records on corridor and entrance cameras of the room map, and identity moves between them",
                       "ground_truth": CAMPUS_TRUTH},
    "unusual_events": {"title": "Unusual events per camera and week", "unit": "events",
                       "source": "Module 1 events and notable records per camera and ISO week",
                       "ground_truth": "Notable tags of the ground truth sprint (Phase B)"},
    "recognition_by_attire": {"title": "Recognition quality by attire", "unit": "share of tracklets",
                              "source": "Module 2 verdicts on tracklets, sliced by the clothing attributes of each tracklet",
                              "ground_truth": "Curated identity links of the ground truth sprint (Phase B); with ground truth identities on a tracklet, the correct share is reported"},
    "camera_health": {"title": "Camera health", "unit": "seconds observed, incidents",
                      "source": public.CATALOGUE["camera_health"]["source"], "ground_truth": public.CATALOGUE["camera_health"]["ground_truth"]},
}


class RecordError(ValueError):
    """A record with a value outside the label vocabulary."""


def _check(name: str, value: Any, allowed: Iterable[str]) -> None:
    if value not in allowed:
        raise RecordError(f"{name} {value!r} is not one of {', '.join(allowed)}")


def _rid(*parts: Any) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:20]


# Writing the records.


def record_behaviour(ctx: Any, camera_id: str, ts: float, person: str, role: str, posture: str, activity: str = "none",
                     teacher_activity: str = "none", objects: Iterable[str] = (), producer: str = "model", ref: Optional[str] = None,
                     attire: Optional[dict[str, str]] = None, role_by: Optional[str] = None) -> dict[str, Any]:
    _check("role", role, ROLES)
    _check("posture", posture, POSTURE)
    _check("activity", activity, ACTIVITY)
    _check("teacher_activity", teacher_activity, TEACHER_ACTIVITY)
    _check("producer", producer, PRODUCERS)
    objs = sorted(set(objects))
    for o in objs:
        _check("object", o, OBJECT_CLASS)
    doc = {"id": _rid("b", camera_id, ts, person), "camera_id": camera_id, "ts": float(ts), "person": person, "role": role, "posture": posture,
           "activity": activity, "teacher_activity": teacher_activity, "objects": objs, "producer": producer, "ref": ref}
    if role_by:
        # How the role was decided, for example "scene" when the vision model chose the teacher on
        # the whole frame rather than on one person's crop.
        doc["role_by"] = str(role_by)
    if attire:
        for k, v in attire.items():
            if k not in ATTIRE_VOCAB:
                raise RecordError(f"attire field {k!r} is not one of {', '.join(ATTIRE_VOCAB)}")
            _check(k, v, ATTIRE_VOCAB[k])
        doc["attire"] = dict(attire)
    ctx.store.put("behaviour", doc["id"], doc, camera_id=camera_id, ts=doc["ts"], global_id=person)
    return doc


def record_scene(ctx: Any, camera_id: str, ts: float, room_state: str, lighting: str = "normal", quality: str = "none",
                 producer: str = "model", ref: Optional[str] = None) -> dict[str, Any]:
    _check("room_state", room_state, ROOM_STATE)
    _check("lighting", lighting, LIGHTING)
    _check("quality", quality, QUALITY)
    _check("producer", producer, PRODUCERS)
    doc = {"id": _rid("s", camera_id, ts), "camera_id": camera_id, "ts": float(ts), "room_state": room_state, "lighting": lighting,
           "quality": quality, "producer": producer, "ref": ref}
    ctx.store.put("scene_state", doc["id"], doc, camera_id=camera_id, ts=doc["ts"])
    return doc


def record_passage(ctx: Any, camera_id: str, ts: float, person: str, direction: str, producer: str = "model", ref: Optional[str] = None) -> dict[str, Any]:
    _check("direction", direction, DIRECTIONS)
    _check("producer", producer, PRODUCERS)
    doc = {"id": _rid("p", camera_id, ts, person, direction), "camera_id": camera_id, "ts": float(ts), "person": person,
           "direction": direction, "producer": producer, "ref": ref}
    ctx.store.put("passage", doc["id"], doc, camera_id=camera_id, ts=doc["ts"], global_id=person)
    return doc


def record_notable(ctx: Any, camera_id: str, ts_start: float, ts_end: float, family: str, producer: str = "human",
                   ref: Optional[str] = None) -> dict[str, Any]:
    _check("family", family, NOTABLE_FAMILY)
    _check("producer", producer, PRODUCERS)
    if ts_end < ts_start:
        raise RecordError("a notable record ends before it starts")
    doc = {"id": _rid("n", camera_id, ts_start, family), "camera_id": camera_id, "ts": float(ts_start), "ts_end": float(ts_end),
           "family": family, "producer": producer, "ref": ref}
    ctx.store.put("notable", doc["id"], doc, camera_id=camera_id, ts=doc["ts"])
    return doc


# Reading them back.


def data_range(ctx: Any) -> tuple[Optional[float], Optional[float]]:
    """First and last time of anything the campus analytics read: tracklets and the four record kinds."""
    lo, hi = public.data_range(ctx)
    for kind in ("behaviour", "scene_state", "passage", "notable"):
        first = ctx.store.query(kind, limit=1, newest_first=False)
        last = ctx.store.query(kind, limit=1, newest_first=True)
        if first:
            lo = first[0]["ts"] if lo is None else min(lo, first[0]["ts"])
            end = last[0].get("ts_end", last[0]["ts"])
            hi = end if hi is None else max(hi, end)
    return lo, hi


def _q(ctx: Any, kind: str, ts_from: Optional[float], ts_to: Optional[float], camera_id: Optional[str] = None) -> list[dict[str, Any]]:
    return ctx.store.query(kind, camera_id=camera_id, ts_from=ts_from, ts_to=ts_to, limit=LIMIT, newest_first=False)


def timetable_of(ctx: Any) -> Optional[Timetable]:
    cfg = ctx.settings.timetable
    if not cfg.configured:
        return None
    return load_site_timetable(cfg)


def classes(tt: Timetable, ts_from: float, ts_to: float, section: Optional[str] = None, room: Optional[str] = None) -> list[dict[str, Any]]:
    """Every timetabled class between two times, with the cameras of its room."""
    first, last = tt.local(ts_from), tt.local(ts_to)
    out = []
    for slot in tt.slots_where(room=room, section=section):
        for a, b in tt.occurrences(slot, first, last):
            if b > ts_from and a < ts_to:
                out.append({"slot": slot, "start": a, "end": b, "room": slot.room, "cameras": tt.rooms.cameras_in(slot.room),
                            "class": f"{slot.label} {tt.local(a):%Y-%m-%d %H:%M}"})
    return sorted(out, key=lambda c: (c["start"], c["room"]))


def _class_key(c: dict[str, Any]) -> dict[str, Any]:
    return {"class": c["class"], "room": c["room"], "section": c["slot"].section, "course_code": c["slot"].course_code,
            "course_title": c["slot"].course_title, "teacher": c["slot"].teacher, "semester": c["slot"].semester,
            "start": c["start"], "end": c["end"], "cameras": c["cameras"]}


def _in_class(rows: list[dict[str, Any]], c: dict[str, Any], start_key: str = "ts") -> list[dict[str, Any]]:
    cams = set(c["cameras"])
    return [r for r in rows if r["camera_id"] in cams and c["start"] <= r[start_key] < c["end"]]


def _frame(ctx: Any, name: str, ts_from: Optional[float], ts_to: Optional[float], **extra: Any) -> dict[str, Any]:
    meta = CATALOGUE[name]
    return {"analytic": name, "set": "campus", "title": meta["title"], "unit": meta["unit"], "site_id": ctx.settings.site,
            "ts_from": ts_from, "ts_to": ts_to, "source": meta["source"], "ground_truth": meta["ground_truth"], **extra}


def _no_timetable(ctx: Any, name: str, ts_from: Optional[float], ts_to: Optional[float]) -> dict[str, Any]:
    return _frame(ctx, name, ts_from, ts_to, rows=[], rows_note=(
        "This site has no timetable (timetable.semesters or timetable.timetable_file), so there are no classes to measure. "
        "The analytic appears once the timetable and room map are configured."))


UNIDENTIFIED = "tracklet:"
# Seconds a person must be seen in a class before they can count as a late arrival or an early exit.
# A short fragment says nothing about when someone came or went, only that the tracker lost them.
MIN_PRESENCE_S = 120.0


def _sightings(ctx: Any, c: dict[str, Any]) -> dict[str, list[float]]:
    """Every moment each person was seen in the class room: tracklet spans, behaviour samples and passages.

    A tracklet without an identity is keyed by its own id (``tracklet:...``). Such a key is a fragment
    of some person, not a person, so the class analytics count it apart from the identified people."""
    seen: dict[str, list[float]] = defaultdict(list)
    for cam in c["cameras"]:
        for t in public._tracklets(ctx, c["start"], c["end"], cam):
            seen[public.person_key(t)] += [max(t["start_ts"], c["start"]), min(t["end_ts"], c["end"])]
        for kind in ("behaviour", "passage"):
            for r in _q(ctx, kind, c["start"], c["end"], cam):
                seen[r["person"]].append(r["ts"])
    return seen


def _presence(ctx: Any, c: dict[str, Any]) -> dict[str, float]:
    """Seconds each identified person was in view during the class, summed over their tracklets."""
    out: dict[str, float] = defaultdict(float)
    for cam in c["cameras"]:
        for t in public._tracklets(ctx, c["start"], c["end"], cam):
            key = public.person_key(t)
            if not key.startswith(UNIDENTIFIED):
                out[key] += max(0.0, min(t["end_ts"], c["end"]) - max(t["start_ts"], c["start"]))
    return out


def _identified(seen: dict[str, list[float]]) -> dict[str, list[float]]:
    return {p: ts for p, ts in seen.items() if not str(p).startswith(UNIDENTIFIED)}


def _headcount(ctx: Any, c: dict[str, Any], bin_s: float) -> int:
    """Most people in view at once during the class: the largest number of tracks on each of the
    room's cameras that overlap at one moment. This counts boxes, not identities, so it does not
    depend on Module 2 getting every id right, and it is the closest figure to a head count."""
    best = 0
    for cam in c["cameras"]:
        spans = [(max(t["start_ts"], c["start"]), min(t["end_ts"], c["end"])) for t in public._tracklets(ctx, c["start"], c["end"], cam)]
        best += max(public.peak_in_view(spans, c["end"] - c["start"] + 1).values(), default=0)
    return best


# The analytics. Each takes the context, a range and options, and returns one result frame.


def attendance(ctx: Any, ts_from: float, ts_to: float, section: Optional[str] = None, room: Optional[str] = None,
               bin_s: Optional[float] = None) -> dict[str, Any]:
    tt = timetable_of(ctx)
    if tt is None:
        return _no_timetable(ctx, "attendance", ts_from, ts_to)
    bin_s = float(bin_s or ctx.settings.analytics.class_bin_seconds)
    rows = []
    for c in classes(tt, ts_from, ts_to, section, room):
        seen = _sightings(ctx, c)
        people = _identified(seen)
        visible: dict[int, set[str]] = defaultdict(set)
        for r in _in_class(_q(ctx, "behaviour", c["start"], c["end"]), c):
            visible[int((r["ts"] - c["start"]) // bin_s)].add(r["person"])
        peak = max(max((len(v) for v in visible.values()), default=0), _headcount(ctx, c, bin_s))
        # "present" counts identified people only; every tracklet Module 2 could not name is a
        # fragment of someone, and counting each as a person inflated a class of 50 to several hundred.
        # An id seen only briefly is most often one person split by Module 2 or a passer-by, so the
        # attendance counts people in view for at least MIN_PRESENCE_S and reports the rest apart.
        time_in = _presence(ctx, c)
        settled = [p for p, ts in people.items() if time_in.get(p, 0.0) >= MIN_PRESENCE_S or
                   (p not in time_in and max(ts) - min(ts) >= MIN_PRESENCE_S)]
        rows.append({**_class_key(c), "present": len(settled), "brief_ids": len(people) - len(settled),
                     "unidentified_fragments": len(seen) - len(people), "peak_visible": peak, "observed": bool(seen)})
    return _frame(ctx, "attendance", ts_from, ts_to, rows=rows, bin_seconds=bin_s,
                  rows_note=None if rows else "No timetabled class falls in this range")


def punctuality(ctx: Any, ts_from: float, ts_to: float, section: Optional[str] = None, room: Optional[str] = None) -> dict[str, Any]:
    tt = timetable_of(ctx)
    if tt is None:
        return _no_timetable(ctx, "punctuality", ts_from, ts_to)
    late_s, early_s = float(ctx.settings.analytics.late_after_seconds), float(ctx.settings.analytics.early_exit_seconds)
    lo, hi = data_range(ctx)
    rows = []
    for c in classes(tt, ts_from, ts_to, section, room):
        seen = _identified(_sightings(ctx, c))
        # Only people seen for a while can be called late or early; a short fragment cannot.
        time_in = _presence(ctx, c)
        settled = {p: ts for p, ts in seen.items() if time_in.get(p, 0.0) >= MIN_PRESENCE_S or
                   (p not in time_in and max(ts) - min(ts) >= MIN_PRESENCE_S)}
        # A class still in progress, or one that starts before the cameras' own footage does, has
        # not yet been seen in full: calling someone "late" or "left early" from a partial window
        # would read a gap in the footage as a fact about the person. Each verdict waits until the
        # window it depends on has actually been observed, and says so instead of guessing.
        late_ready = lo is not None and lo <= c["start"] + late_s
        # Leaving early is only known once the room's own cameras have been watched into the last
        # stretch of the class: another camera's later footage says nothing about this room.
        room_hi = max((t for ts in _sightings(ctx, c).values() for t in ts), default=None)
        early_ready = room_hi is not None and room_hi >= c["end"] - early_s
        late = sorted(p for p, ts in settled.items() if min(ts) > c["start"] + late_s) if late_ready else []
        early = sorted(p for p, ts in settled.items() if max(ts) < c["end"] - early_s) if early_ready else []
        rows.append({**_class_key(c), "present": len(settled), "late": late, "early_exit": early,
                     "late_share": (len(late) / len(settled) if settled else None) if late_ready else None,
                     "early_exit_share": (len(early) / len(settled) if settled else None) if early_ready else None,
                     "late_ready": late_ready, "early_exit_ready": early_ready})
    return _frame(ctx, "punctuality", ts_from, ts_to, rows=rows, late_after_seconds=late_s, early_exit_seconds=early_s)


def phones_and_heads_down(ctx: Any, ts_from: float, ts_to: float, section: Optional[str] = None, room: Optional[str] = None,
                          bin_s: Optional[float] = None) -> dict[str, Any]:
    tt = timetable_of(ctx)
    if tt is None:
        return _no_timetable(ctx, "phones_and_heads_down", ts_from, ts_to)
    bin_s = float(bin_s or ctx.settings.analytics.class_bin_seconds)
    rows = []
    for c in classes(tt, ts_from, ts_to, section, room):
        bins: dict[int, dict[str, set[str]]] = defaultdict(lambda: {"visible": set(), "using_phone": set(), "head_down": set()})
        for r in _in_class(_q(ctx, "behaviour", c["start"], c["end"]), c):
            if r["role"] != "student":
                continue
            b = bins[int((r["ts"] - c["start"]) // bin_s)]
            b["visible"].add(r["person"])
            if r["activity"] in ("using_phone", "head_down"):
                b[r["activity"]].add(r["person"])
        series = [{"bin_start": c["start"] + k * bin_s, "visible": len(v["visible"]), "phones": len(v["using_phone"]), "heads_down": len(v["head_down"])}
                  for k, v in sorted(bins.items())]
        seen = sum(s["visible"] for s in series)
        rows.append({**_class_key(c), "series": series,
                     "phone_share": sum(s["phones"] for s in series) / seen if seen else None,
                     "heads_down_share": sum(s["heads_down"] for s in series) / seen if seen else None})
    return _frame(ctx, "phones_and_heads_down", ts_from, ts_to, rows=rows, bin_seconds=bin_s)


def activity_mix(ctx: Any, ts_from: float, ts_to: float, camera_id: Optional[str] = None) -> dict[str, Any]:
    per: dict[str, Counter] = defaultdict(Counter)
    for r in _q(ctx, "behaviour", ts_from, ts_to, camera_id):
        if r["role"] == "student":
            per[r["person"]][r["activity"]] += 1
    rows = [{"person": p, "samples": sum(c.values()), "shares": {a: c[a] / sum(c.values()) for a in ACTIVITY if c[a]}} for p, c in sorted(per.items())]
    return _frame(ctx, "activity_mix", ts_from, ts_to, rows=rows)


def teacher_activity(ctx: Any, ts_from: float, ts_to: float, section: Optional[str] = None, room: Optional[str] = None) -> dict[str, Any]:
    tt = timetable_of(ctx)
    if tt is None:
        return _no_timetable(ctx, "teacher_activity", ts_from, ts_to)
    rows = []
    for c in classes(tt, ts_from, ts_to, section, room):
        n = Counter(r["teacher_activity"] for r in _in_class(_q(ctx, "behaviour", c["start"], c["end"]), c) if r["role"] == "teacher")
        total = sum(n.values())
        rows.append({**_class_key(c), "samples": total, "shares": {a: n[a] / total for a in TEACHER_ACTIVITY if n[a]} if total else {},
                     "shares_note": None if total else "No teacher was recorded during this class"})
    return _frame(ctx, "teacher_activity", ts_from, ts_to, rows=rows)


def room_state(ctx: Any, ts_from: float, ts_to: float, camera_id: Optional[str] = None) -> dict[str, Any]:
    tt = timetable_of(ctx)
    hold = float(ctx.settings.analytics.scene_hold_seconds)
    by_cam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in _q(ctx, "scene_state", ts_from, ts_to, camera_id):
        by_cam[r["camera_id"]].append(r)
    rows = []
    for cam, recs in sorted(by_cam.items()):
        recs.sort(key=lambda r: r["ts"])
        segments: list[dict[str, Any]] = []
        for r, nxt in zip(recs, recs[1:] + [None]):
            # A record speaks for the room until the next one, but not across a gap in observation such as a night.
            end = min(nxt["ts"], r["ts"] + hold) if nxt is not None else r["ts"]
            if segments and segments[-1]["room_state"] == r["room_state"] and segments[-1]["end"] >= r["ts"]:
                segments[-1]["end"] = end
            else:
                segments.append({"room_state": r["room_state"], "start": r["ts"], "end": end})
        seconds = Counter()
        for s in segments:
            seconds[s["room_state"]] += s["end"] - s["start"]
        agree = None
        if tt is not None and tt.rooms.room_of(cam):
            checks = [(tt.session_for_camera(cam, r["ts"]) is not None) == (r["room_state"] == "class_in_progress") for r in recs]
            agree = sum(checks) / len(checks)
        rows.append({"camera_id": cam, "segments": segments, "seconds": dict(seconds), "hold_seconds": hold, "agrees_with_timetable": agree,
                     "agrees_note": None if agree is not None else "No timetable room is mapped to this camera"})
    return _frame(ctx, "room_state", ts_from, ts_to, rows=rows)


def object_share(ctx: Any, ts_from: float, ts_to: float, section: Optional[str] = None, room: Optional[str] = None) -> dict[str, Any]:
    tt = timetable_of(ctx)
    if tt is None:
        return _no_timetable(ctx, "object_share", ts_from, ts_to)
    rows = []
    for c in classes(tt, ts_from, ts_to, section, room):
        has: dict[str, set[str]] = defaultdict(set)
        for r in _in_class(_q(ctx, "behaviour", c["start"], c["end"]), c):
            if r["role"] == "student":
                has[r["person"]].update(r["objects"])
        n = len(has)
        rows.append({**_class_key(c), "students": n,
                     "laptop_share": sum("laptop" in o for o in has.values()) / n if n else None,
                     "bag_share": sum(bool(o & {"bag", "backpack"}) for o in has.values()) / n if n else None})
    return _frame(ctx, "object_share", ts_from, ts_to, rows=rows)


def corridor_flows(ctx: Any, ts_from: float, ts_to: float, bin_s: Optional[float] = None) -> dict[str, Any]:
    tt = timetable_of(ctx)
    kinds = tt.rooms.room_kind if tt is not None else {}
    cams = sorted(c for c, r in (tt.rooms.camera_room.items() if tt is not None else []) if kinds.get(r) in ("corridor", "entrance"))
    if not cams:
        return _frame(ctx, "corridor_flows", ts_from, ts_to, rows=[], moves=[],
                      rows_note="The room map names no corridor or entrance camera, so there are no corridor flows to count")
    bin_s = float(bin_s or ctx.settings.analytics.bin_seconds)
    counts: dict[tuple[str, int], Counter] = defaultdict(Counter)
    for cam in cams:
        for r in _q(ctx, "passage", ts_from, ts_to, cam):
            counts[(cam, int(r["ts"] // bin_s))][r["direction"]] += 1
    rows = [{"camera_id": cam, "bin_start": b * bin_s, "in": c["in"], "out": c["out"]} for (cam, b), c in sorted(counts.items())]
    moves = [m for m in public.flows(ctx, ts_from, ts_to)["rows"] if m["from_camera"] in cams and m["to_camera"] in cams]
    return _frame(ctx, "corridor_flows", ts_from, ts_to, rows=rows, moves=moves, cameras=cams, bin_seconds=bin_s)


def unusual_events(ctx: Any, ts_from: float, ts_to: float, camera_id: Optional[str] = None) -> dict[str, Any]:
    def week(ts: float) -> str:
        y, w, _ = local(ts).isocalendar()
        return f"{y}-W{w:02d}"

    events: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for e in _q(ctx, "event", ts_from, ts_to, camera_id):
        events[(e["camera_id"], week(e["ts_start"]))][e["kind"]] += 1
    notable: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for n in _q(ctx, "notable", ts_from, ts_to, camera_id):
        notable[(n["camera_id"], week(n["ts"]))][n["family"]] += 1
    keys = sorted(set(events) | set(notable))
    rows = [{"camera_id": c, "week": w, "events": dict(events.get((c, w), {})), "notable": dict(notable.get((c, w), {})),
             "total": sum(events.get((c, w), Counter()).values()) + sum(notable.get((c, w), Counter()).values())} for c, w in keys]
    return _frame(ctx, "unusual_events", ts_from, ts_to, rows=rows)


def recognition_by_attire(ctx: Any, ts_from: float, ts_to: float, camera_id: Optional[str] = None) -> dict[str, Any]:
    slices: dict[tuple[str, str], Counter] = defaultdict(Counter)
    truth: dict[tuple[str, str], list[tuple[str, Optional[str]]]] = defaultdict(list)
    for t in public._tracklets(ctx, ts_from, ts_to, camera_id):
        attrs = t.get("attributes") or {}
        for key in ATTIRE_KEYS:
            value = attrs.get(key)
            if value in (None, "", "unset", "cannot_see"):
                continue
            slices[(key, value)][t.get("verdict") or "undecided"] += 1
            if t.get("gt_identity"):
                truth[(key, value)].append((t["gt_identity"], t.get("global_id")))
    rows = []
    for (key, value), c in sorted(slices.items()):
        n = sum(c.values())
        rows.append({"attribute": key, "value": value, "tracklets": n, "known_share": c["known"] / n, "unknown_share": c["unknown"] / n,
                     "ambiguous_share": c["ambiguous"] / n, "correct_share": _correct_share(truth.get((key, value), [])),
                     "correct_note": None if truth.get((key, value)) else "No tracklet in this slice carries a ground truth identity"})
    return _frame(ctx, "recognition_by_attire", ts_from, ts_to, rows=rows,
                  rows_note=None if rows else "No tracklet in this range has clothing attributes yet")


def _correct_share(pairs: list[tuple[str, Optional[str]]]) -> Optional[float]:
    """Share of tracklets whose id is the one most often given to their true person (a majority mapping)."""
    if not pairs:
        return None
    best: dict[str, str] = {}
    for gt in {g for g, _ in pairs}:
        ids = Counter(p for g, p in pairs if g == gt and p)
        if ids:
            best[gt] = ids.most_common(1)[0][0]
    return sum(1 for g, p in pairs if p and best.get(g) == p) / len(pairs)


def camera_health(ctx: Any, ts_from: float, ts_to: float, camera_id: Optional[str] = None) -> dict[str, Any]:
    out = public.camera_health(ctx, ts_from, ts_to, camera_id)
    out.update(analytic="camera_health", set="campus")
    return out


ANALYTICS: dict[str, Callable[..., dict[str, Any]]] = {
    "attendance": attendance, "punctuality": punctuality, "phones_and_heads_down": phones_and_heads_down, "activity_mix": activity_mix,
    "teacher_activity": teacher_activity, "room_state": room_state, "object_share": object_share, "corridor_flows": corridor_flows,
    "unusual_events": unusual_events, "recognition_by_attire": recognition_by_attire, "camera_health": camera_health,
}
# Analytics over classes take a section or a room; the others take a camera.
CLASS_BASED = {"attendance", "punctuality", "phones_and_heads_down", "teacher_activity", "object_share"}
BINNED = {"attendance", "phones_and_heads_down", "corridor_flows"}


# One class in detail: every person seen in the room, when they came and went, what they were seen
# doing, and a rule based suggestion for the register that an operator confirms or overrides.

# Activities that count as off task. This is a description of what the camera saw a person doing,
# not a judgement of what they were thinking: "on task" means only that none of these was seen.
OFF_TASK = ("using_phone", "head_down", "talking")


def class_detail(ctx: Any, room: str, start: float) -> dict[str, Any]:
    """Per person rows and class level figures for the class in ``room`` that starts at ``start``."""
    from parallax.analytics import class_mode, teachers

    tt = timetable_of(ctx)
    if tt is None:
        return {"found": False, "note": "This site has no timetable"}
    found = [c for c in classes(tt, start - 1, start + 1, room=room) if abs(c["start"] - start) < 1]
    if not found:
        return {"found": False, "note": f"No timetabled class in {room} starts at that time"}
    c = found[0]
    late_s = float(ctx.settings.analytics.late_after_seconds)
    early_s = float(ctx.settings.analytics.early_exit_seconds)
    bin_s = float(ctx.settings.analytics.class_bin_seconds)
    seen = _sightings(ctx, c)
    time_in = _presence(ctx, c)
    people = _identified(seen)
    stamps = [t for ts in seen.values() for t in ts]
    obs_from, obs_to = (min(stamps), max(stamps)) if stamps else (None, None)
    observed_s = (obs_to - obs_from) if stamps else 0.0
    behaviour = [r for r in _in_class(_q(ctx, "behaviour", c["start"], c["end"]), c) if not str(r["person"]).startswith(UNIDENTIFIED)]
    per: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in behaviour:
        per[r["person"]].append(r)
    names = teachers.names_by_person(ctx)
    early_ready = obs_to is not None and obs_to >= c["end"] - early_s
    late_ready = obs_from is not None and obs_from <= c["start"] + late_s
    rows = []
    for p, ts in people.items():
        recs = per.get(p, [])
        role = Counter(r["role"] for r in recs).most_common(1)[0][0] if recs else None
        acts = Counter(r["activity"] for r in recs if r["role"] == "student")
        n_act = sum(acts.values())
        postures = Counter(r["posture"] for r in recs)
        secs = time_in.get(p, max(ts) - min(ts))
        first, last = min(ts), max(ts)
        late = late_ready and first > c["start"] + late_s
        left = early_ready and last < c["end"] - early_s
        share = secs / observed_s if observed_s else None
        if secs < MIN_PRESENCE_S:
            advice, why = "ignore", "Seen for under two minutes: most likely a piece of another person's id, not a separate person"
        elif share is not None and share >= 0.5 and not late and not left:
            advice, why = "present", f"In view for {share:.0%} of the observed class"
        else:
            reasons = [f"in view for only {share:.0%} of the observed class" if share is not None and share < 0.5 else None,
                       "arrived late" if late else None, "left early" if left else None]
            advice, why = "review", "Check before marking: " + ", ".join(r for r in reasons if r)
        rows.append({"person": p, "name": names.get(p), "role": role, "first_seen": first, "last_seen": last, "time_in_s": secs,
                     "observed_share": share, "late": late, "left_early": left, "samples": len(recs),
                     "activity_shares": {a: acts[a] / n_act for a in ACTIVITY if acts[a]} if n_act else {},
                     "posture_shares": {k: v / len(recs) for k, v in postures.items()} if recs else {},
                     "on_task_share": (sum(v for a, v in acts.items() if a not in OFF_TASK) / n_act) if n_act else None,
                     "objects": sorted({o for r in recs for o in r.get("objects", [])}),
                     "recommendation": advice, "recommendation_reason": why})
    rows.sort(key=lambda r: (r["recommendation"] == "ignore", r["first_seen"]))
    series = []
    bins: dict[int, dict[str, set[str]]] = defaultdict(lambda: {"seen": set(), "on_task": set(), "phones": set(), "writing": set(),
                                                                "writing_or_down": set()})
    for r in behaviour:
        if r["role"] != "student":
            continue
        b = bins[int((r["ts"] - c["start"]) // bin_s)]
        b["seen"].add(r["person"])
        if r["activity"] not in OFF_TASK:
            b["on_task"].add(r["person"])
        if r["activity"] == "using_phone":
            b["phones"].add(r["person"])
        if r["activity"] == "writing":
            b["writing"].add(r["person"])
        if r["activity"] in ("writing", "head_down"):
            b["writing_or_down"].add(r["person"])
    for k, v in sorted(bins.items()):
        series.append({"bin_start": c["start"] + k * bin_s, **{name: len(ids) for name, ids in v.items()}})
    students = [r for r in rows if r["role"] == "student" and r["on_task_share"] is not None]
    teacher_rows = [r for r in rows if r["role"] == "teacher"]
    tshares = Counter(r["teacher_activity"] for r in behaviour if r["role"] == "teacher")
    ttotal = sum(tshares.values())
    return {"found": True, **_class_key(c), "head_count": _headcount(ctx, c, bin_s),
            "observed_from": obs_from, "observed_to": obs_to, "late_ready": late_ready, "early_exit_ready": early_ready,
            "suggest_present": sum(r["recommendation"] == "present" for r in rows),
            "suggest_review": sum(r["recommendation"] == "review" for r in rows),
            "brief_ids": sum(r["recommendation"] == "ignore" for r in rows),
            "unidentified_fragments": len(seen) - len(people),
            "students_with_samples": len(students),
            "on_task_students": sum(r["on_task_share"] >= 0.5 for r in students),
            "phone_share": _share(behaviour, "using_phone"), "writing_share": _share(behaviour, "writing"),
            "on_task_share": (sum(1 for r in behaviour if r["role"] == "student" and r["activity"] not in OFF_TASK) /
                              max(1, sum(1 for r in behaviour if r["role"] == "student"))) if behaviour else None,
            "teacher_ids": [r["person"] for r in teacher_rows],
            "teacher_activity_shares": {a: tshares[a] / ttotal for a in TEACHER_ACTIVITY if tshares[a]} if ttotal else {},
            "series": series, "bin_seconds": bin_s, "rows": rows,
            "mode": class_mode.get_mode(ctx, c["room"], c["start"]), "mode_labels": class_mode.LABELS,
            "mode_suggestion": class_mode.suggest(series, series),
            "late_after_seconds": late_s, "early_exit_seconds": early_s, "min_presence_seconds": MIN_PRESENCE_S,
            "off_task_activities": list(OFF_TASK), "alerts": _class_alerts(ctx, c)}


# Event kinds a class page lists: phone use and crowding are raised in class, falls and left bags too.
CLASS_ALERT_KINDS = ("phone_use", "crowding", "fall", "abandoned_object", "aggression")


def _class_alerts(ctx: Any, c: dict[str, Any]) -> list[dict[str, Any]]:
    """The anomaly events raised on the class's cameras during the class, newest last."""
    rows = [e for e in _q(ctx, "event", c["start"], c["end"]) if e.get("kind") in CLASS_ALERT_KINDS and e.get("camera_id") in set(c["cameras"])]
    return [{"event_id": e.get("event_id") or e.get("id"), "kind": e["kind"], "camera_id": e["camera_id"], "ts": e.get("ts_start", e.get("ts")),
             "severity": str(e.get("severity", "")), "status": str(e.get("status", "")),
             "person": (e.get("payload") or {}).get("global_id")} for e in sorted(rows, key=lambda e: e.get("ts_start", 0))]


def _share(behaviour: list[dict[str, Any]], activity: str) -> Optional[float]:
    students = [r for r in behaviour if r["role"] == "student"]
    return sum(r["activity"] == activity for r in students) / len(students) if students else None


def compute(ctx: Any, name: str, ts_from: float, ts_to: float, camera_id: Optional[str] = None, section: Optional[str] = None,
            room: Optional[str] = None, bin_s: Optional[float] = None) -> dict[str, Any]:
    if name not in ANALYTICS:
        raise KeyError(name)
    kw: dict[str, Any] = {}
    if name in CLASS_BASED:
        kw.update(section=section, room=room)
    elif name != "corridor_flows":
        kw["camera_id"] = camera_id
    if name in BINNED:
        kw["bin_s"] = bin_s
    return ANALYTICS[name](ctx, ts_from, ts_to, **kw)
