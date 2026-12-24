"""The public analytics set (Phase A P2), computed from the stored tracklets, events, activity
summaries, alerts and the event log of one site.

Each analytic returns a result with the same frame: its name, the site, the time range, ``source``
(which stored records produced the numbers) and ``ground_truth`` (what the numbers are checked
against, or a sentence saying why there is none). A person is counted by their pseudonymous id
when Module 2 gave one, and by their tracklet otherwise, so an unidentified person still counts
once per tracklet.

Ground truth on MEVA site A is the Kitware activity labels (``activities.jsonl`` in
``analytics.truth_dir``). They list every evaluation level activity with its actors, so they give
true activity counts per camera and a lower bound on how many people each clip holds (people who
took part in no labelled activity are not listed). Flows and dwell times are checked against the
GPS logs in P3; until then they are monitors without truth.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

from parallax.core.sitetime import local

LIMIT = 2_000_000
# A tracklet is stored at its start time; one that began this long before the range can still
# overlap it, so the query reaches back this far.
REACH_BACK_S = 900.0

CATALOGUE: dict[str, dict[str, str]] = {
    "occupancy": {
        "title": "Occupancy per camera and peak hours",
        "unit": "people",
        "source": "Module 2 tracklets: the most people in view of each camera at the same moment in each time bin (overlapping tracks)",
        "ground_truth": "MEVA activity labels give a lower bound per clip (labelled actors); compared in truth_check",
    },
    "flows": {
        "title": "Flows between cameras",
        "unit": "people",
        "source": "Module 2 identities: consecutive sightings of one id on two different cameras",
        "ground_truth": "No ground truth yet: P3 measures transitions against the MEVA GPS logs, and until then this is a monitor",
    },
    "dwell": {
        "title": "Dwell time per zone",
        "unit": "seconds",
        "source": "Module 2 tracklets grouped into visits per zone (reid.zones, or one zone per camera)",
        "ground_truth": "No ground truth yet: P3 measures paths against the MEVA GPS logs, and until then this is a monitor",
    },
    "activity_counts": {
        "title": "Activity counts",
        "unit": "events",
        "source": "Module 1 events per camera and kind, beside the labelled MEVA activities per camera and kind",
        "ground_truth": "MEVA activity labels (Kitware evaluation level), counted over the same range",
    },
    "unknown_rate": {
        "title": "Unknown person rate",
        "unit": "share of decided tracklets",
        "source": "Module 2 verdicts on tracklets: known, unknown (new provisional id), ambiguous, or not yet decided",
        "ground_truth": "Not checkable here: MEVID labels only a subset of the people in view, so a true unknown rate is not defined",
    },
    "camera_health": {
        "title": "Camera health",
        "unit": "seconds observed, incidents",
        "source": "Activity summaries (windows a camera produced), dropped feeds in the event log and health alerts",
        "ground_truth": "Not needed: health is measured from the pipeline itself",
    },
}


# The ground truth sentences above describe MEVA site A, whose truth files the site names in
# analytics.truth_dir. A public site without them (such as CHIRLA, site B) gets these instead.
WITHOUT_TRUTH: dict[str, str] = {
    "occupancy": "No occupancy truth on this site, so this is a monitor",
    "flows": "No path truth on this site, so this is a monitor",
    "dwell": "No path truth on this site, so this is a monitor",
    "activity_counts": "No activity labels on this site, so only Module 1 events are counted",
    "unknown_rate": "Not checked on this site: its identity truth is scored by the Module 2 suite, not by this analytic",
    "camera_health": "Not needed: health is measured from the pipeline itself",
}


def ground_truth(ctx: Any, name: str) -> str:
    """What this analytic is checked against on this site, in one sentence."""
    if getattr(ctx.settings.analytics, "truth_dir", None):
        return CATALOGUE[name]["ground_truth"]
    return WITHOUT_TRUTH.get(name, CATALOGUE[name]["ground_truth"])


def _frame(ctx: Any, name: str, ts_from: Optional[float], ts_to: Optional[float], **extra: Any) -> dict[str, Any]:
    meta = CATALOGUE[name]
    return {"analytic": name, "title": meta["title"], "unit": meta["unit"], "site_id": ctx.settings.site,
            "ts_from": ts_from, "ts_to": ts_to, "source": meta["source"], "ground_truth": ground_truth(ctx, name), **extra}


def _tracklets(ctx: Any, ts_from: Optional[float], ts_to: Optional[float], camera_id: Optional[str] = None) -> list[dict[str, Any]]:
    lo = None if ts_from is None else ts_from - REACH_BACK_S
    rows = ctx.store.query("tracklet", camera_id=camera_id, ts_from=lo, ts_to=ts_to, limit=LIMIT, newest_first=False)
    return [t for t in rows if (ts_from is None or t["end_ts"] >= ts_from) and (ts_to is None or t["start_ts"] <= ts_to)]


def person_key(t: dict[str, Any]) -> str:
    return t.get("global_id") or f"tracklet:{t['tracklet_id']}"


def data_range(ctx: Any) -> tuple[Optional[float], Optional[float]]:
    """First and last stored tracklet time, the default range of every analytic."""
    first = ctx.store.query("tracklet", limit=1, newest_first=False)
    last = ctx.store.query("tracklet", limit=1, newest_first=True)
    if not first:
        return None, None
    return float(first[0]["start_ts"]), float(max(last[0]["end_ts"], first[0]["end_ts"]))


# Ground truth.


def load_truth(settings: Any) -> Optional[list[dict[str, Any]]]:
    """The labelled MEVA activities of the site with their times, or None without truth. Each clip
    is placed in time by the site camera whose recording it is, the same way the live pipeline
    times that recording, so truth and measurements share one clock."""
    folder = settings.analytics.truth_dir
    if not folder or not (Path(folder) / "activities.jsonl").is_file():
        return None
    starts = {clip: (cam, t0) for clip, (cam, t0, _) in clip_windows(settings).items()}
    fps = float(settings.analytics.truth_fps)
    out = []
    with (Path(folder) / "activities.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            a = json.loads(line)
            hit = starts.get(a["clip"])
            if hit is None:
                continue
            cam, t0 = hit
            out.append({**a, "camera_id": cam, "clip_start": t0, "ts_start": t0 + a["start_frame"] / fps, "ts_end": t0 + a["end_frame"] / fps})
    return out


def clip_name(source: str) -> str:
    """The MEVA clip a recording holds: its file name up to the ``.r13`` release tag, which both the
    original videos and the display proxies carry."""
    name = Path(source).name
    return name.split(".r13.")[0] if ".r13." in name else Path(source).stem


def clip_windows(settings: Any) -> dict[str, tuple[str, float, float]]:
    """Clip name to (camera, start, end), with each clip five minutes long like every MEVA clip."""
    out: dict[str, tuple[str, float, float]] = {}
    for cam in settings.cameras:
        if cam.start_time is None:
            continue
        clip = clip_name(cam.source)
        t0 = cam.start_time.timestamp() + float(cam.clock_offset_s or 0.0)
        out[clip] = (cam.camera_id, t0, t0 + 300.0)
    return out


def _in(ts_from: Optional[float], ts_to: Optional[float]) -> Callable[[float], bool]:
    return lambda t: (ts_from is None or t >= ts_from) and (ts_to is None or t <= ts_to)


# The analytics.


def peak_in_view(spans: list[tuple[float, float]], bin_s: float) -> dict[int, int]:
    """Most tracks in view at the same moment, per time bin, from (start, end) spans on one camera.

    A person is one box at a time, so the number of tracks that overlap at one moment is a head
    count. Counting the different ids or tracks seen anywhere in a bin instead counts every
    fragment the tracker or Module 2 split a person into, which made a room of fifty read 141."""
    events = sorted([(a, 1) for a, b in spans if b >= a] + [(b, -1) for a, b in spans if b >= a], key=lambda e: (e[0], e[1]))
    out: dict[int, int] = {}
    cur, prev = 0, None
    for t, d in events:
        if prev is not None and cur > 0:
            for b in range(int(prev // bin_s), int(max(prev, t - 1e-6) // bin_s) + 1):
                out[b] = max(out.get(b, 0), cur)
        cur += d
        prev = t
        if cur > 0:
            b = int(t // bin_s)
            out[b] = max(out.get(b, 0), cur)
    return out


def occupancy(ctx: Any, ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_id: Optional[str] = None,
              bin_s: Optional[float] = None) -> dict[str, Any]:
    bin_s = float(bin_s or ctx.settings.analytics.bin_seconds)
    rows = _tracklets(ctx, ts_from, ts_to, camera_id)
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for t in rows:
        lo = max(t["start_ts"], ts_from) if ts_from is not None else t["start_ts"]
        hi = min(t["end_ts"], ts_to) if ts_to is not None else t["end_ts"]
        spans[t["camera_id"]].append((lo, hi))
    # People per bin is the most people in view at once; per hour of the day, the largest of those
    # peaks summed over cameras at any one moment would need a joint sweep, so each hour reports
    # the sum of each camera's own peak in that hour, which is an upper bound and says so.
    series = []
    hourly: dict[int, int] = defaultdict(int)
    for cam, sp in sorted(spans.items()):
        peaks_cam = peak_in_view(sp, bin_s)
        for b, n in sorted(peaks_cam.items()):
            series.append({"camera_id": cam, "bin_start": b * bin_s, "bin_end": (b + 1) * bin_s, "people": n})
        per_hour: dict[int, int] = {}
        for b, n in peak_in_view(sp, 3600.0).items():
            h = local(b * 3600).hour
            per_hour[h] = max(per_hour.get(h, 0), n)
        for h, n in per_hour.items():
            hourly[h] += n
    peaks = {}
    for r in series:
        if r["people"] > peaks.get(r["camera_id"], {"people": -1})["people"]:
            peaks[r["camera_id"]] = r
    hours = sorted(({"hour": h, "people": n} for h, n in hourly.items()), key=lambda r: (-r["people"], r["hour"]))
    return _frame(ctx, "occupancy", ts_from, ts_to, bin_seconds=bin_s, rows=series, peak_per_camera=list(peaks.values()),
                  peak_hours=hours[:3], hours=sorted(hours, key=lambda r: r["hour"]), truth_check=_occupancy_truth(ctx, rows, ts_from, ts_to, camera_id))


def labelled_lower_bound(acts: list[dict[str, Any]]) -> int:
    """The fewest people a clip's labels prove were present: the largest number of distinct actors
    in person activities that run at the same moment. MEVA actor ids are track ids, so one person
    can carry several over a clip, and an activity with more than one actor may name a door, a bag
    or a vehicle; only single actor person activities are counted, and only at one instant, where
    two labelled actors must be two people."""
    spans = [(a["start_frame"], a["end_frame"], a["actors"][0]) for a in acts
             if a.get("activity", "").startswith("person_") and len(a.get("actors") or []) == 1]
    best = 0
    for f, _, _ in spans:
        best = max(best, len({actor for s0, s1, actor in spans if s0 <= f <= s1}))
    return best


def _occupancy_truth(ctx: Any, rows: list[dict[str, Any]], ts_from: Optional[float], ts_to: Optional[float],
                     camera_id: Optional[str]) -> Optional[dict[str, Any]]:
    truth = load_truth(ctx.settings)
    if truth is None:
        return None
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in truth:
        by_clip[a["clip"]].append(a)
    # A clip is checked only where the pipeline processed its camera at that time: the activity log
    # writes one window per camera per processed stretch, empty scenes included.
    window = float(ctx.settings.activity.window_seconds)
    processed: dict[str, list[float]] = defaultdict(list)
    for w in ctx.store.query("activity", limit=LIMIT, newest_first=False):
        if w.get("window_start") is not None:
            processed[w["camera_id"]].append(float(w["window_start"]))
    keep = _in(ts_from, ts_to)
    clips, not_replayed = [], 0
    for clip, (cam, t0, t1) in sorted(clip_windows(ctx.settings).items(), key=lambda kv: kv[1][1]):
        if (camera_id and cam != camera_id) or not keep(t0) or clip not in by_clip:
            continue
        bound = labelled_lower_bound(by_clip[clip])
        if bound == 0:
            continue
        if not any(ws < t1 and ws + window > t0 for ws in processed.get(cam, [])):
            not_replayed += 1
            continue
        seen = {person_key(t) for t in rows if t["camera_id"] == cam and t["end_ts"] >= t0 and t["start_ts"] < t1}
        clips.append({"clip": clip, "camera_id": cam, "labelled_lower_bound": bound, "measured_people": len(seen),
                      "below_lower_bound": len(seen) < bound})
    below = sum(c["below_lower_bound"] for c in clips)
    return {"clips": clips, "clips_checked": len(clips), "clips_below_lower_bound": below, "clips_not_replayed": not_replayed,
            "note": ("The lower bound is the most people the labels show at one moment; a clip below it shows fewer people "
                     "than were certainly there, so people were missed or merged. Clips the pipeline has not processed are not checked.")}


def flows(ctx: Any, ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_id: Optional[str] = None) -> dict[str, Any]:
    rows = [t for t in _tracklets(ctx, ts_from, ts_to) if t.get("global_id")]
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in rows:
        by_id[t["global_id"]].append(t)
    moves: dict[tuple[str, str], list[float]] = defaultdict(list)
    people: dict[tuple[str, str], set[str]] = defaultdict(set)
    for gid, ts in by_id.items():
        ts.sort(key=lambda t: t["start_ts"])
        for a, b in zip(ts, ts[1:]):
            if a["camera_id"] == b["camera_id"]:
                continue
            if camera_id and camera_id not in (a["camera_id"], b["camera_id"]):
                continue
            key = (a["camera_id"], b["camera_id"])
            moves[key].append(max(0.0, b["start_ts"] - a["end_ts"]))
            people[key].add(gid)
    out = [{"from_camera": f, "to_camera": t, "moves": len(g), "people": len(people[(f, t)]),
            "median_transit_s": statistics.median(g), "min_transit_s": min(g)} for (f, t), g in moves.items()]
    out.sort(key=lambda r: (-r["moves"], r["from_camera"], r["to_camera"]))
    return _frame(ctx, "flows", ts_from, ts_to, rows=out, identities=len(by_id))


def _zones(settings: Any) -> dict[str, list[str]]:
    zones = dict(settings.reid.zones or {})
    placed = {c for cams in zones.values() for c in cams}
    for cam in sorted({c.camera_id for c in settings.cameras}):
        if cam not in placed:
            zones[cam] = [cam]
    return zones


def dwell(ctx: Any, ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_id: Optional[str] = None) -> dict[str, Any]:
    gap = float(ctx.settings.analytics.visit_gap_seconds)
    zones = _zones(ctx.settings)
    zone_of = {c: z for z, cams in zones.items() for c in cams}
    spans: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for t in _tracklets(ctx, ts_from, ts_to, camera_id):
        z = zone_of.get(t["camera_id"])
        if z is not None:
            spans[(z, person_key(t))].append((t["start_ts"], t["end_ts"]))
    visits: dict[str, list[float]] = defaultdict(list)
    for (z, _), ss in spans.items():
        ss.sort()
        lo, hi = ss[0]
        for a, b in ss[1:]:
            if a - hi <= gap:
                hi = max(hi, b)
            else:
                visits[z].append(hi - lo)
                lo, hi = a, b
        visits[z].append(hi - lo)
    out = []
    for z, d in sorted(visits.items()):
        d.sort()
        out.append({"zone": z, "cameras": zones[z], "visits": len(d), "mean_s": statistics.fmean(d), "median_s": statistics.median(d),
                    "p90_s": d[min(len(d) - 1, int(round(0.9 * (len(d) - 1))))], "max_s": d[-1]})
    return _frame(ctx, "dwell", ts_from, ts_to, rows=out, visit_gap_seconds=gap,
                  zones_from="reid.zones" if ctx.settings.reid.zones else "one zone per camera (the site file names no zones)")


def activity_counts(ctx: Any, ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_id: Optional[str] = None) -> dict[str, Any]:
    events = ctx.store.query("event", camera_id=camera_id, ts_from=ts_from, ts_to=ts_to, limit=LIMIT, newest_first=False)
    detected = Counter((e["camera_id"], e["kind"]) for e in events)
    rows = [{"camera_id": c, "kind": k, "count": n} for (c, k), n in sorted(detected.items())]
    truth = load_truth(ctx.settings)
    labelled = None
    if truth is not None:
        keep = _in(ts_from, ts_to)
        hits = Counter((a["camera_id"], a["activity"]) for a in truth if keep(a["ts_start"]) and (not camera_id or a["camera_id"] == camera_id))
        labelled = [{"camera_id": c, "activity": k, "count": n} for (c, k), n in sorted(hits.items())]
    return _frame(ctx, "activity_counts", ts_from, ts_to, rows=rows, labelled=labelled,
                  matched_kinds=[], matched_note=(
                      "No detected kind has a MEVA activity counterpart yet, so the two lists are shown side by side and not scored. "
                      "A kind is scored once a Module 1 model detects a MEVA activity class.") if labelled is not None else None)


def unknown_rate(ctx: Any, ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_id: Optional[str] = None) -> dict[str, Any]:
    per: dict[str, Counter] = defaultdict(Counter)
    for t in _tracklets(ctx, ts_from, ts_to, camera_id):
        per[t["camera_id"]][t.get("verdict") or "undecided"] += 1
    total: Counter = Counter()
    rows = []
    for cam, c in sorted(per.items()):
        total.update(c)
        rows.append(_rate_row(c, camera_id=cam))
    return _frame(ctx, "unknown_rate", ts_from, ts_to, rows=rows, site=_rate_row(total))


def _rate_row(c: Counter, **key: Any) -> dict[str, Any]:
    decided = c["known"] + c["unknown"] + c["ambiguous"]
    return {**key, "known": c["known"], "unknown": c["unknown"], "ambiguous": c["ambiguous"], "undecided": c["undecided"],
            "unknown_rate": (c["unknown"] / decided) if decided else None,
            "unknown_rate_note": None if decided else "No tracklet in this range has a Module 2 decision yet"}


def camera_health(ctx: Any, ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_id: Optional[str] = None) -> dict[str, Any]:
    window = float(ctx.settings.activity.window_seconds)
    windows = Counter(a["camera_id"] for a in ctx.store.query("activity", camera_id=camera_id, ts_from=ts_from, ts_to=ts_to, limit=LIMIT))
    keep = _in(ts_from, ts_to)
    dropped: Counter = Counter()
    for r in ctx.log.records(kind="feed_dropped"):
        cam = (r.get("payload") or {}).get("camera_id")
        if cam and (not camera_id or cam == camera_id):
            dropped[cam] += 1
    incidents: dict[str, Counter] = defaultdict(Counter)
    for a in ctx.store.query("alert", camera_id=camera_id, limit=LIMIT):
        if a.get("kind") == "health" and keep(float(a.get("ts") or 0.0)):
            incidents[a["camera_id"]][(a.get("facts") or {}).get("type") or a.get("rule_name") or "health"] += 1
    recordings = Counter(c.camera_id for c in ctx.settings.cameras)
    cams = sorted(set(recordings) | set(windows) | set(dropped) | set(incidents))
    rows = [{"camera_id": c, "recordings": recordings.get(c, 0), "observed_s": windows.get(c, 0) * window, "windows": windows.get(c, 0),
             "feeds_dropped": dropped.get(c, 0), "health_alerts": dict(incidents.get(c, {}))} for c in cams if not camera_id or c == camera_id]
    return _frame(ctx, "camera_health", ts_from, ts_to, rows=rows, window_seconds=window)


ANALYTICS: dict[str, Callable[..., dict[str, Any]]] = {
    "occupancy": occupancy, "flows": flows, "dwell": dwell, "activity_counts": activity_counts,
    "unknown_rate": unknown_rate, "camera_health": camera_health,
}


def compute(ctx: Any, name: str, ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_id: Optional[str] = None,
            **opts: Any) -> dict[str, Any]:
    """One analytic over a range; without a range, over everything the site has stored."""
    if name not in ANALYTICS:
        raise KeyError(name)
    if ts_from is None and ts_to is None:
        ts_from, ts_to = data_range(ctx)
    return ANALYTICS[name](ctx, ts_from, ts_to, camera_id, **opts)
