"""Remove anomaly events (and their alerts) whose stored window falls outside their camera's
actual recording (D-16).

Watching a clip for one of these events failed with "No recording of camera X covers this time",
and that message was correct: the event's own ``ts_start``/``ts_end`` sit outside anything the
camera ever recorded for that session. This is not one event, it is most of them (checked in
aggregate: camera ids, timestamps and counts only, never a frame, a crop or case text). The
most likely explanation is that these are leftovers from an earlier processing run, made before
this week's footage and camera-config edits, that were never cleared before the site was
reprocessed. They point at a time nothing was ever recorded and so can never produce a clip.

A fall or abandoned-object event is kept only if its window fits inside one of its camera's real
recording sessions (the same recording the live pipeline actually opens for a clip), with the same
60 second tolerance the clip player itself allows. Anything else is dropped, along with any alert
that names it.

Dry run by default; pass --apply to write. Prints aggregate counts only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from sqlalchemy import select

from parallax.core.config import load_settings
from parallax.core.context import Context
from parallax.core.store import docs
from parallax.live.clips import MAX_CLIP_SECONDS
from parallax.perception.video import Feed

ANOMALY_KINDS = ("fall", "abandoned_object")


def _camera_spans(settings) -> dict[str, list[tuple[float, float]]]:
    spans: dict[str, list[tuple[float, float]]] = {}
    for cam in settings.cameras:
        if "://" in cam.source:
            continue
        try:
            feed = Feed(cam)
        except RuntimeError:
            continue
        spans.setdefault(cam.camera_id, []).append((feed.start_ts, feed.start_ts + feed.duration))
        feed.close()
    return spans


def _covered(ev: dict[str, Any], spans: list[tuple[float, float]]) -> bool:
    return any(s - MAX_CLIP_SECONDS <= ev["ts_start"] and ev["ts_end"] <= e + MAX_CLIP_SECONDS for s, e in spans)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True, type=Path)
    ap.add_argument("--apply", action="store_true", help="Write the deletions; otherwise only report counts.")
    args = ap.parse_args()

    settings = load_settings(args.site)
    ctx = Context.from_settings(settings)
    spans = _camera_spans(settings)

    with ctx.store.engine.connect() as conn:
        event_ids = [r[0] for r in conn.execute(select(docs.c.id).where(docs.c.site_id == ctx.store._site("event"), docs.c.kind == "event"))]
        alert_ids = [r[0] for r in conn.execute(select(docs.c.id).where(docs.c.site_id == ctx.store._site("alert"), docs.c.kind == "alert"))]

    bad_events: list[str] = []
    by_camera: dict[str, int] = {}
    for event_id in event_ids:
        ev = ctx.store.get("event", event_id)
        if not ev or ev.get("kind") not in ANOMALY_KINDS:
            continue
        if not _covered(ev, spans.get(ev["camera_id"], [])):
            bad_events.append(event_id)
            by_camera[ev["camera_id"]] = by_camera.get(ev["camera_id"], 0) + 1
    bad_set = set(bad_events)

    matching_alerts = []
    for alert_id in alert_ids:
        a = ctx.store.get("alert", alert_id)
        if a and a.get("subject") in bad_set:
            matching_alerts.append(alert_id)

    if args.apply:
        for alert_id in matching_alerts:
            ctx.store.delete("alert", alert_id)
        for event_id in bad_events:
            ctx.store.delete("event", event_id)
        if bad_events:
            ctx.log.append("anomaly_stale_events_dropped", "repair-script", {"dropped_events": len(bad_events), "dropped_alerts": len(matching_alerts), "by_camera": by_camera})

    mode = "Applied" if args.apply else "Dry run (pass --apply to write)"
    print(f"{mode}: {len(bad_events)} stale events found, {len(matching_alerts)} alerts referencing them, by camera {by_camera}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
