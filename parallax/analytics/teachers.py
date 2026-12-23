"""Teacher names linked to Module 2 person ids, and search by a teacher's name (decision DEC-13, v0.6).

The timetable names the teacher of every class (DEC-12). The vision model labels each tracked person
in a classroom as student or teacher (``behaviour`` records). A person who is labelled teacher again
and again during the classes of one teacher, in the rooms of those classes, is most likely that
teacher, so the teacher's name is linked to the person's id.

A wrong link would put a real person's name on someone else's movements, so a link is made only on
repeated evidence and stays open to review:

* only identified people (Module 2 ids) are linked, never an unnamed track fragment;
* in each class, the person must hold most of the teacher labels and at least ``MIN_SAMPLES`` of them;
* a link records the classes and label counts it rests on, and starts as ``inferred``;
* an operator can confirm or reject it, and a rejected link is never inferred again;
* only names that the timetable gives as teachers are ever linked: never a student's name.

Every search by name and every confirmation or rejection is written to the hash chained event log.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any, Optional

from parallax.analytics import campus, public

KIND = "person_name"
# Teacher labels a person needs in one class, and the share of that class's teacher labels they must hold.
MIN_SAMPLES = 3
MIN_SHARE = 0.5
TITLES = {"dr", "mr", "ms", "mrs", "miss", "prof", "professor", "engr", "sir", "madam", "maam"}
# How alike two name words must be to match, so a spelling such as "Mozam" finds "Moazam".
WORD_MATCH = 0.8


def _words(name: str) -> list[str]:
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return [w for w in re.findall(r"[a-z]+", text) if w not in TITLES and len(w) > 1]


def name_matches(query: str, name: str) -> bool:
    """Whether a typed name, such as "Dr. Mozam", names this teacher: every word typed (titles
    aside) must closely match a word of the name."""
    q, n = _words(query), _words(name)
    if not q or not n:
        return False
    return all(any(SequenceMatcher(None, a, b).ratio() >= WORD_MATCH for b in n) for a in q)


def teacher_names(ctx: Any) -> list[str]:
    """Every person the timetable names as a teacher, one name each."""
    tt = campus.timetable_of(ctx)
    return sorted({one for s in tt.slots for one in _split(s.teacher)}) if tt is not None else []


def _split(teacher: str) -> list[str]:
    """A class taught by two people lists both, one per line or separated by a semicolon."""
    return [t.strip() for t in re.split(r"[\n;]", teacher or "") if t.strip()]


def infer_links(ctx: Any, ts_from: Optional[float] = None, ts_to: Optional[float] = None) -> dict[str, Any]:
    """Link each timetabled teacher to the person labelled teacher in their classes. Returns counts."""
    tt = campus.timetable_of(ctx)
    if tt is None:
        return {"classes": 0, "linked": 0, "note": "no timetable"}
    lo, hi = public.data_range(ctx)
    ts_from = lo if ts_from is None else ts_from
    ts_to = hi if ts_to is None else ts_to
    if ts_from is None or ts_to is None:
        return {"classes": 0, "linked": 0, "note": "no tracklets"}
    rejected = {(d["global_id"], d["name"]) for d in ctx.store.query(KIND, limit=100_000) if d.get("status") == "rejected"}
    evidence: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {"classes": [], "samples": 0})
    n_classes = 0
    for c in campus.classes(tt, ts_from, ts_to):
        names = _split(c["slot"].teacher)
        if len(names) != 1:
            continue  # a class with two listed teachers cannot say which one a person is
        rows = [r for r in campus._in_class(campus._q(ctx, "behaviour", c["start"], c["end"]), c)
                if r["role"] == "teacher" and not str(r["person"]).startswith(campus.UNIDENTIFIED)]
        n_classes += 1
        if not rows:
            continue
        votes = Counter(r["person"] for r in rows)
        person, n = votes.most_common(1)[0]
        if n < MIN_SAMPLES or n / len(rows) < MIN_SHARE or (person, names[0]) in rejected:
            continue
        e = evidence[(person, names[0])]
        e["classes"].append({"class": c["class"], "room": c["room"], "start": c["start"], "end": c["end"], "teacher_labels": n, "of": len(rows)})
        e["samples"] += n
    linked = 0
    for (gid, name), e in evidence.items():
        doc_id = f"{gid}:{name}"
        old = ctx.store.get(KIND, doc_id)
        status = old.get("status") if old and old.get("status") in ("confirmed", "rejected") else "inferred"
        doc = {"id": doc_id, "global_id": gid, "name": name, "status": status, "classes": e["classes"], "teacher_labels": e["samples"],
               "source": "timetable teacher of the class and the vision model's teacher role label", "updated": time.time()}
        ctx.store.put(KIND, doc_id, doc, global_id=gid, status=status)
        linked += 1
    ctx.log.append("teacher_links_inferred", "analytics", {"classes": n_classes, "links": linked, "ts_from": ts_from, "ts_to": ts_to})
    return {"classes": n_classes, "linked": linked}


def links(ctx: Any, global_id: Optional[str] = None, include_rejected: bool = False) -> list[dict[str, Any]]:
    rows = ctx.store.query(KIND, global_id=global_id, limit=100_000)
    return [d for d in rows if include_rejected or d.get("status") != "rejected"]


def names_by_person(ctx: Any) -> dict[str, str]:
    """The linked name of each person id; a confirmed link wins over an inferred one."""
    best: dict[str, dict[str, Any]] = {}
    for d in links(ctx):
        cur = best.get(d["global_id"])
        rank = (d["status"] == "confirmed", d.get("teacher_labels", 0))
        if cur is None or rank > (cur["status"] == "confirmed", cur.get("teacher_labels", 0)):
            best[d["global_id"]] = d
    return {g: d["name"] for g, d in best.items()}


def review(ctx: Any, global_id: str, name: str, status: str, actor: str = "operator") -> dict[str, Any]:
    if status not in ("confirmed", "rejected"):
        raise ValueError("status must be confirmed or rejected")
    if name not in teacher_names(ctx):
        raise ValueError("only a teacher named in the timetable can be linked to a person")
    doc_id = f"{global_id}:{name}"
    doc = ctx.store.get(KIND, doc_id) or {"id": doc_id, "global_id": global_id, "name": name, "classes": [], "teacher_labels": 0,
                                          "source": "set by an operator"}
    doc.update({"status": status, "reviewed_by": actor, "updated": time.time()})
    ctx.store.put(KIND, doc_id, doc, global_id=global_id, status=status)
    ctx.log.append("teacher_link_reviewed", actor, {"global_id": global_id, "name": name, "status": status})
    return doc


def find_by_name(ctx: Any, query: str) -> Optional[dict[str, Any]]:
    """The people linked to a teacher's name typed in a search, or None when the query names no teacher.

    The answer says which timetable teachers the query matched and which person ids carry those names,
    so a name that matches a teacher who is not linked to anyone yet is reported as such."""
    teachers = [t for t in teacher_names(ctx) if name_matches(query, t)]
    if not teachers:
        return None
    people = [d for d in links(ctx) if d["name"] in teachers]
    ctx.log.append("name_search", "operator", {"query": query, "teachers": teachers, "people": sorted({d["global_id"] for d in people})})
    return {"teachers": teachers, "people": people}
