"""Short video clips cut from recorded footage.

An operator who reads a claim, an event or a sighting can watch the seconds around it. The clip
is cut from the original recording, never from the annotated live stream, so it shows exactly
what the camera saw. Clips are written once as WebM (VP8, which every browser plays) into the
evidence folder and served from there afterwards. Live RTSP cameras have no recording on disk, so
they have no clips.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from parallax.core.context import Context
from parallax.perception.video import Feed

MAX_CLIP_SECONDS = 60.0
EVENT_PAD_SECONDS = 10.0
SIGHTING_PAD_SECONDS = 3.0


class ClipError(Exception):
    """The clip cannot be made; the message says why, in words an operator can act on."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def resolve_window(ctx: Context, ref: Optional[str] = None, event_id: Optional[str] = None, tracklet_id: Optional[str] = None) -> dict[str, Any]:
    """Turn an evidence reference, an event id or a tracklet id into a camera and a time window."""
    if ref and ref.startswith("events/"):
        event_id = Path(ref).stem
    if event_id:
        ev = ctx.store.get("event", event_id)
        if not ev:
            raise ClipError(404, f"Event {event_id} was not found.")
        return {"camera_id": ev["camera_id"], "ts_from": ev["ts_start"] - EVENT_PAD_SECONDS, "ts_to": ev["ts_end"] + EVENT_PAD_SECONDS, "subject": event_id, "highlight": list(ev.get("tracklet_ids") or [])}
    if ref and not tracklet_id:
        # Sighting thumbnails are named after their tracklet, but camera ids may contain the same
        # separator, so the tracklet is looked up by its stored thumbnail reference instead.
        match = next((t for t in ctx.store.query("tracklet", limit=100000) if t.get("thumb_ref") == ref), None)
        if match is None:
            raise ClipError(404, "No sighting or event uses this evidence image, so there is no clip to cut.")
        tracklet_id = match["tracklet_id"]
    if tracklet_id:
        t = ctx.store.get("tracklet", tracklet_id)
        if not t:
            raise ClipError(404, f"Sighting {tracklet_id} was not found.")
        return {"camera_id": t["camera_id"], "ts_from": t["start_ts"] - SIGHTING_PAD_SECONDS, "ts_to": t["end_ts"] + SIGHTING_PAD_SECONDS, "subject": tracklet_id, "highlight": [tracklet_id]}
    raise ClipError(400, "Say which clip to cut: an evidence reference, an event id or a tracklet id.")


def make_clip(ctx: Context, camera_id: str, ts_from: float, ts_to: float, highlight: Optional[list[str]] = None) -> str:
    """Cut [ts_from, ts_to] from the recording of ``camera_id`` that covers it; return the evidence ref.

    Every person the system tracked in that window is drawn with their box and global id, in the
    same colour as on the live wall. The people in ``highlight`` (the event's or the sighting's
    tracklets) get a thicker box. Identities are read from the store, so a clip shows the ids as
    they were decided, including after a provisional merge.
    """
    if ts_to <= ts_from:
        raise ClipError(400, "The clip must end after it starts.")
    feed = _recording_for(ctx, camera_id, (ts_from + ts_to) / 2)
    try:
        start_ts = max(ts_from, feed.start_ts)
        end_ts = min(ts_to, feed.start_ts + feed.duration, start_ts + MAX_CLIP_SECONDS)
        first = int((start_ts - feed.start_ts) * feed.fps)
        last = int((end_ts - feed.start_ts) * feed.fps)
        tracks = _tracks_in(ctx, camera_id, start_ts, end_ts, set(highlight or []))
        # The name includes what is drawn, so a clip is cut again when identities change.
        drawn = hashlib.sha1("|".join(sorted(f"{t['id']}={t['label']}={t['hl']}" for t in tracks)).encode()).hexdigest()[:8]
        ref = f"clips/{_safe(camera_id)}_{first}_{last}_{int(feed.start_ts)}_{drawn}.webm"
        path = ctx.store.evidence_path(ref)
        if path.exists() and path.stat().st_size > 0:
            return ref
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part.webm")
        feed.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        writer = None
        max_w = ctx.settings.live.stream_max_width
        try:
            for idx in range(first, last + 1):
                ok, img = feed.cap.read()
                if not ok:
                    break
                scale = 1.0
                if img.shape[1] > max_w:
                    scale = max_w / img.shape[1]
                    img = cv2.resize(img, (max_w, int(img.shape[0] * scale)))
                ts = feed.start_ts + idx / feed.fps
                _draw_tracks(img, tracks, ts, scale)
                _stamp(img, camera_id, ts)
                if writer is None:
                    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"VP80"), feed.fps, (img.shape[1], img.shape[0]))
                    if not writer.isOpened():
                        raise ClipError(500, "This OpenCV build cannot write WebM video, so clips are unavailable.")
                writer.write(img)
        finally:
            if writer is not None:
                writer.release()
        if writer is None:
            tmp.unlink(missing_ok=True)
            raise ClipError(404, "The recording has no frames in this time window.")
        tmp.replace(path)
        return ref
    finally:
        feed.close()


def _recording_for(ctx: Context, camera_id: str, ts: float) -> Feed:
    cams = [c for c in ctx.settings.cameras if c.camera_id == camera_id]
    if not cams:
        raise ClipError(404, f"Camera {camera_id} is not in the site configuration.")
    best: Optional[tuple[float, Feed]] = None
    for cam in cams:
        if "://" in cam.source:
            continue
        try:
            feed = Feed(cam)
        except RuntimeError:
            continue
        end = feed.start_ts + feed.duration
        gap = 0.0 if feed.start_ts <= ts <= end else min(abs(ts - feed.start_ts), abs(ts - end))
        if best is None or gap < best[0]:
            if best is not None:
                best[1].close()
            best = (gap, feed)
        else:
            feed.close()
    if best is None:
        raise ClipError(404, f"Camera {camera_id} has no recording on disk, so there is no clip to cut.")
    if best[0] > MAX_CLIP_SECONDS:
        best[1].close()
        raise ClipError(404, f"No recording of camera {camera_id} covers this time.")
    return best[1]


def _tracks_in(ctx: Context, camera_id: str, start_ts: float, end_ts: float, highlight: set[str]) -> list[dict[str, Any]]:
    """Tracklets on this camera that overlap the window, with their sampled boxes and labels."""
    out = []
    for t in ctx.store.query("tracklet", camera_id=camera_id, ts_to=end_ts, limit=100000):
        if t.get("end_ts", 0) < start_ts:
            continue
        tb = ctx.store.get("track_boxes", t["tracklet_id"])
        if not tb or not tb.get("ts"):
            continue
        gid = t.get("global_id")
        verdict = t.get("verdict")
        label = gid or ("ambiguous" if verdict == "ambiguous" else "?")
        out.append({
            "id": t["tracklet_id"],
            "gid": gid,
            "label": label,
            "hl": t["tracklet_id"] in highlight,
            "ts": np.asarray(tb["ts"], np.float64),
            "boxes": np.asarray(tb["boxes"], np.float32),
        })
    return out


# Boxes are sampled a few times a second; between samples the box is interpolated, and a box is
# kept on screen for this long past its last sample so it does not flicker at the sampling rate.
HOLD_SECONDS = 0.4


def _draw_tracks(img, tracks: list[dict[str, Any]], ts: float, scale: float) -> None:
    from parallax.live.runtime import id_colour

    for t in tracks:
        times = t["ts"]
        if ts < times[0] - HOLD_SECONDS or ts > times[-1] + HOLD_SECONDS:
            continue
        box = [float(np.interp(ts, times, t["boxes"][:, k])) * scale for k in range(4)]
        x1, y1, x2, y2 = (int(v) for v in box)
        col = id_colour(t["gid"])
        thick = 3 if t["hl"] else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
        (tw, th), _ = cv2.getTextSize(t["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        top = max(th + 6, y1)
        cv2.rectangle(img, (x1, top - th - 6), (x1 + tw + 6, top), col, -1)
        cv2.putText(img, t["label"], (x1 + 3, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)


def _stamp(img, camera_id: str, ts: float) -> None:
    text = f"{camera_id}  {_dt.datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')}"
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (20, 20, 20), -1)
    cv2.putText(img, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)
