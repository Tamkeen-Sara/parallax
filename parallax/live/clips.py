"""Short video clips cut from recorded footage.

An operator who reads a claim, an event or a sighting can watch the seconds around it. The clip
is cut from the original recording, never from the annotated live stream, so it shows exactly
what the camera saw. Clips are written once as WebM (VP8, which every browser plays) into the
evidence folder and served from there afterwards. Live RTSP cameras have no recording on disk, so
they have no clips.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from parallax.core.context import Context
from parallax.core.sitetime import local
from parallax.perception.video import Feed

MAX_CLIP_SECONDS = 60.0
EVENT_PAD_SECONDS = 10.0
SIGHTING_PAD_SECONDS = 3.0


class ClipError(Exception):
    """The clip cannot be made; the message says why, in words an operator can act on."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class _ClipWriter:
    """Writes the annotated clip frames to WebM (VP8). OpenCV's built-in VP8 writer has no speed
    knob and encodes far slower than real time, which is what made cutting a clip so slow; ffmpeg's
    libvpx, given a fast deadline, encodes the same VP8 stream in a fraction of the time. Falls back
    to the OpenCV writer when ffmpeg is not installed, so a workstation without it still gets clips."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        import shutil

        self.path, self.fps, self.size = path, fps, size
        self.proc = None
        self.writer = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            import subprocess

            cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                   "-r", f"{fps:g}", "-i", "-", "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "5", "-b:v", "2M",
                   str(path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
            if not self.writer.isOpened():
                raise ClipError(500, "This OpenCV build cannot write WebM video, so clips are unavailable.")

    def write(self, img) -> None:
        if self.proc is not None:
            self.proc.stdin.write(img.tobytes())
        else:
            self.writer.write(img)

    def close(self) -> bool:
        """Releases the writer; returns whether anything was written."""
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise ClipError(500, "ffmpeg failed writing the clip.")
            return self.path.exists() and self.path.stat().st_size > 0
        if self.writer is not None:
            self.writer.release()
            return True
        return False


def resolve_window(ctx: Context, ref: Optional[str] = None, event_id: Optional[str] = None, tracklet_id: Optional[str] = None) -> dict[str, Any]:
    """Turn an evidence reference, an event id or a tracklet id into a camera and a time window."""
    if ref and ref.startswith("events/"):
        event_id = Path(ref).stem
    if event_id:
        ev = ctx.store.get("event", event_id)
        if not ev:
            raise ClipError(404, f"Event {event_id} was not found.")
        marker = {"kind": ev.get("kind") or "event", "ts_start": ev["ts_start"], "ts_end": ev["ts_end"], "bbox": (ev.get("payload") or {}).get("bbox")}
        return {"camera_id": ev["camera_id"], "ts_from": ev["ts_start"] - EVENT_PAD_SECONDS, "ts_to": ev["ts_end"] + EVENT_PAD_SECONDS, "subject": event_id, "highlight": list(ev.get("tracklet_ids") or []), "event": marker}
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


def make_clip(ctx: Context, camera_id: str, ts_from: float, ts_to: float, highlight: Optional[list[str]] = None, event: Optional[dict[str, Any]] = None,
              neutral: bool = False, describe: Optional[dict[str, str]] = None, max_seconds: float = MAX_CLIP_SECONDS) -> str:
    """Cut [ts_from, ts_to] from the recording of ``camera_id`` that covers it; return the evidence ref.

    Every person the system tracked in that window is drawn with their box and global id, in the
    same colour as on the live wall. The people in ``highlight`` (the event's or the sighting's
    tracklets) get a thicker box. Identities are read from the store, so a clip shows the ids as
    they were decided, including after a provisional merge. For an event clip, ``event`` marks the
    moment: while it lasts, the involved person (or the object) is boxed in red with the event
    kind, and the time bar names the event.

    With ``neutral`` the clip carries no identity: the highlighted person is boxed and called "this
    person" and everyone else is a grey "other". The annotation review screen uses it, because a
    global id on both clips of a pair would give away the answer to "same person or not".
    """
    if ts_to <= ts_from:
        raise ClipError(400, "The clip must end after it starts.")
    # Only the first ``max_seconds`` of the window are cut, so the recording is chosen for the middle
    # of that part. The middle of the whole window can fall in another recording, or in none, when
    # an event lasts long, such as a bag left in place for hours.
    feed = _recording_for(ctx, camera_id, ts_from + min(ts_to - ts_from, max_seconds) / 2)
    try:
        start_ts = max(ts_from, feed.start_ts)
        end_ts = min(ts_to, feed.start_ts + feed.duration, start_ts + max_seconds)
        first = int((start_ts - feed.start_ts) * feed.fps)
        last = int((end_ts - feed.start_ts) * feed.fps)
        tracks = _tracks_in(ctx, camera_id, start_ts, end_ts, set(highlight or []), neutral, describe)
        # The name includes what is drawn, so a clip is cut again when identities change.
        drawn = hashlib.sha1(("|".join(sorted(f"{t['id']}={t['label']}={t['hl']}={t.get('desc')}" for t in tracks)) + f"|{event}|{feed.cam.frame_size}|{DRAWING}").encode()).hexdigest()[:8]
        ref = f"clips/{_safe(camera_id)}_{first}_{last}_{int(feed.start_ts)}_{drawn}{'_n' if neutral else ''}.webm"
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
                # Boxes were measured on the original video. The recording on disk may be a reduced
                # copy of it (``frame_size`` then holds the original size), so the boxes are scaled
                # from the original width to the width that is drawn, not from the copy's width.
                copy_w, copy_h = img.shape[1], img.shape[0]
                full_w, full_h = feed.cam.frame_size or (copy_w, copy_h)
                view = _close_view(tracks, full_w, full_h) if neutral else (0.0, 0.0, float(full_w))
                if view[2] < full_w:
                    k = copy_w / full_w
                    x, y, w = int(view[0] * k), int(view[1] * k), int(view[2] * k)
                    img = cv2.resize(img[y:y + int(w * copy_h / copy_w), x:x + w], (copy_w, copy_h), interpolation=cv2.INTER_CUBIC)
                if copy_w > max_w:
                    img = cv2.resize(img, (max_w, int(copy_h * max_w / copy_w)))
                scale = img.shape[1] / view[2]
                ts = feed.start_ts + idx / feed.fps
                active = event if event and _event_active(event, ts) else None
                _draw_tracks(img, tracks, ts, scale, active, (view[0], view[1]))
                _stamp(img, camera_id, ts, active)
                if writer is None:
                    writer = _ClipWriter(tmp, feed.fps, (img.shape[1], img.shape[0]))
                writer.write(img)
        finally:
            wrote = writer.close() if writer is not None else False
        if not wrote:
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


def _tracks_in(ctx: Context, camera_id: str, start_ts: float, end_ts: float, highlight: set[str], neutral: bool = False,
               describe: Optional[dict[str, str]] = None) -> list[dict[str, Any]]:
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
        if neutral:
            gid, label = None, ("this person" if t["tracklet_id"] in highlight else "other")
        out.append({
            "id": t["tracklet_id"],
            "gid": gid,
            "label": label,
            "hl": t["tracklet_id"] in highlight,
            "neutral": neutral,
            "desc": (describe or {}).get(t["tracklet_id"]),
            "ts": np.asarray(tb["ts"], np.float64),
            "boxes": np.asarray(tb["boxes"], np.float32),
        })
    return out


# Boxes are sampled a few times a second; between samples the box is interpolated, and a box is
# kept on screen for this long past its last sample so it does not flicker at the sampling rate.
HOLD_SECONDS = 0.4
# Pixels between the person in question and their box, and the height from which its line is doubled.
BOX_GAP = 4
TALL_BOX = 120
# Part of every clip's name, raised when the drawing changes, so an old clip is not shown again.
DRAWING = 2


EVENT_RED = (40, 40, 230)
NEUTRAL_TARGET = (0, 150, 255)  # BGR orange: the person the question is about
NEUTRAL_OTHER = (150, 150, 150)
# A fall is flagged at one instant; its marker stays up a little before and after so it is seen.
EVENT_LEAD_SECONDS = 1.0
EVENT_TAIL_SECONDS = 3.0


def _event_active(event: dict[str, Any], ts: float) -> bool:
    return event["ts_start"] - EVENT_LEAD_SECONDS <= ts <= event["ts_end"] + EVENT_TAIL_SECONDS


def _event_label(event: dict[str, Any]) -> str:
    return str(event["kind"]).replace("_", " ").upper()


def _tag(img, text: str, x: int, bottom: int, bg, fg=(20, 20, 20)) -> int:
    """A filled label whose bottom edge sits at ``bottom``; returns its top edge."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    bottom = max(th + 6, bottom)
    cv2.rectangle(img, (x, bottom - th - 6), (x + tw + 6, bottom), bg, -1)
    cv2.putText(img, text, (x + 3, bottom - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, fg, 1, cv2.LINE_AA)
    return bottom - th - 6


def _close_view(tracks: list[dict[str, Any]], width: float, height: float) -> tuple[float, float, float]:
    """Left edge, top edge and width of the part of the picture to show, in original pixels.

    A reviewer judges one person, who is often a few dozen pixels tall in a wide outdoor view. The
    view keeps the picture's shape, holds everywhere that person goes in the clip with room around
    them, and enlarges the picture at most three times, because more only enlarges the blur."""
    boxes = [t["boxes"] for t in tracks if t["hl"]]
    if not boxes:
        return 0.0, 0.0, float(width)
    b = np.concatenate(boxes)
    x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    w = min(width, max(width / 3, 1.6 * (x2 - x1), 1.6 * (y2 - y1) * width / height))
    h = w * height / width
    return (float(np.clip((x1 + x2 - w) / 2, 0, width - w)), float(np.clip((y1 + y2 - h) / 2, 0, height - h)), float(w))


def _draw_tracks(img, tracks: list[dict[str, Any]], ts: float, scale: float, event: Optional[dict[str, Any]] = None,
                 origin: tuple[float, float] = (0.0, 0.0)) -> None:
    from parallax.live.runtime import id_colour

    for t in sorted(tracks, key=lambda t: t["hl"]):  # the person in question is drawn last, on top
        times = t["ts"]
        if ts < times[0] - HOLD_SECONDS or ts > times[-1] + HOLD_SECONDS:
            continue
        box = [(float(np.interp(ts, times, t["boxes"][:, k])) - origin[k % 2]) * scale for k in range(4)]
        x1, y1, x2, y2 = (int(v) for v in box)
        marked = event is not None and t["hl"]
        col = EVENT_RED if marked else id_colour(t["gid"])
        if t.get("neutral"):
            col = NEUTRAL_TARGET if t["hl"] else NEUTRAL_OTHER
        # In a wide view a person is only a few pixels across, so the line is thin and the box of the
        # person in question stands a little outside the body: nothing is drawn over the person.
        if t["hl"]:
            x1, y1, x2, y2 = x1 - BOX_GAP, y1 - BOX_GAP, x2 + BOX_GAP, y2 + BOX_GAP
        thick = 2 if t["hl"] and y2 - y1 >= TALL_BOX else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
        if t.get("neutral") and not t["hl"]:
            continue  # A grey box says "someone else" by itself; a label would cover the people behind it.
        top = _tag(img, t["label"], x1, y1 - 1, col, (255, 255, 255) if marked else (20, 20, 20))
        if t.get("desc"):
            _tag(img, str(t["desc"])[:46], x1, min(img.shape[0] - 2, y2 + 20), col, (20, 20, 20))
        if marked:
            _tag(img, _event_label(event), x1, top - 2, EVENT_RED, (255, 255, 255))
    if event is not None and event.get("bbox") and not any(t["hl"] for t in tracks):
        x1, y1, x2, y2 = (int(v * scale) for v in event["bbox"])
        cv2.rectangle(img, (x1, y1), (x2, y2), EVENT_RED, 3)
        _tag(img, _event_label(event), x1, y1, EVENT_RED, (255, 255, 255))


def _stamp(img, camera_id: str, ts: float, event: Optional[dict[str, Any]] = None) -> None:
    text = f"{camera_id}  {local(ts).strftime('%Y-%m-%d %H:%M:%S')}"
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), EVENT_RED if event else (20, 20, 20), -1)
    if event:
        text += f"   {_event_label(event)}"
    cv2.putText(img, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)
