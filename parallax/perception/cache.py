"""Perception computed once on a GPU, served frame by frame to the live pipeline.

Shared perception (detection, tracking, pose) and the appearance embedder are the expensive part
of every frame: on a laptop CPU they take several seconds per frame of CHIRLA, far slower than
real time. Everything after them (Re-ID decisions, Module 1 checks, search, the agent) is cheap.
So perception can run once, on a Kaggle GPU or the lab workstation, with exactly the same code,
and be stored; the live pipeline then reads each frame's results from the store while it decodes
the video for display. Decisions are still made live, in real time.

A cache holds, per sampled frame and in playback order: each person's observation (box, local
track id, keypoints, ground-truth id), each object observation, and each person's appearance
embedding. Frames are keyed by camera and timestamp, which both sides compute identically from
the recording's start time and frame index.

Set ``perception.cache`` in the site file to a cache path to run live from it.
"""

from __future__ import annotations

import datetime as dt
import pickle
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.core.schemas import ObjectObservation, Observation
from parallax.core.sitetime import local, zone_of
from parallax.perception.pipeline import PerceptionResult
from parallax.perception.video import Frame


def frame_key(camera_id: str, ts: float, utc_offset_s: Optional[float] = None, timezone: Optional[str] = None) -> tuple[str, str]:
    """Camera and the footage's wall-clock time, to the hundredth of a second.

    Frames are matched on the wall-clock reading of the recording, which every machine agrees on.
    A timestamp of this platform is a true Unix time on the site's clock (``parallax.core.sitetime``),
    so its wall-clock reading is taken in the site's zone, or in ``timezone`` when a cache names the
    zone it was built in. Caches built before sites had a zone hold Unix times read in the zone of the
    machine that built them; ``utc_offset_s`` is that machine's offset and gives the same reading.
    """
    ts = round(float(ts), 2)
    if utc_offset_s is not None:
        t = dt.datetime(1970, 1, 1) + dt.timedelta(seconds=ts + utc_offset_s)
    else:
        t = local(ts, zone_of(timezone) if timezone else None)
    return camera_id, t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{round(t.microsecond / 10000) % 100:02d}"


def sessions_of(settings) -> list[list]:
    """Recordings in playback sessions, in the order the live runtime plays them."""
    from parallax.perception.video import group_sessions

    return group_sessions(settings.cameras, settings.perception.sample_fps, settings.live.session_gap_s)


class ProxyWriter:
    """A reduced display copy of one recording, holding exactly the sampled frames.

    Frame k of the proxy is the k-th sampled frame, and the proxy's frame rate is the sampling
    rate, so a feed reading the proxy at that rate meets the same frames at the times the cache
    stores for it. H.264 through ffmpeg when it is installed (a few megabytes per five minute
    clip), otherwise OpenCV's MPEG-4 writer.
    """

    def __init__(self, path: Path, fps: float, width: int):
        self.path, self.fps, self.width = Path(path), fps, width
        self.size: Optional[tuple[int, int]] = None
        self.source_size: Optional[tuple[int, int]] = None
        self.proc = None
        self.writer = None
        self.frames = 0

    def _open(self, w: int, h: int) -> None:
        import shutil
        import subprocess

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.source_size = (w, h)
        tw = min(self.width, w)
        self.size = (tw - tw % 2, int(round(h * tw / w / 2)) * 2)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.size[0]}x{self.size[1]}",
                   "-r", f"{self.fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(self.path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            import cv2

            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)

    def write(self, image: np.ndarray) -> int:
        """Write one sampled frame and return its index in the proxy."""
        import cv2

        if self.size is None:
            self._open(image.shape[1], image.shape[0])
        small = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        if self.proc is not None:
            self.proc.stdin.write(small.tobytes())
        else:
            self.writer.write(small)
        self.frames += 1
        return self.frames - 1

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.path}")
        if self.writer is not None:
            self.writer.release()


def build_cache(settings, out_path: str | Path, appearance_dir: Optional[Path] = None, appearance_version: Optional[str] = None,
                log_every: int = 500, proxy_dir: Optional[str | Path] = None, proxy_width: int = 960, channels: Optional[list] = None) -> Path:
    """Run perception and the appearance embedder over every recording of a site and store it.

    ``proxy_dir``: also write a display proxy of each recording there (``<stem>.mp4``), so the
    replay machine needs the proxies and the cache, not the original videos. Frame times and
    indices in the cache then follow the proxy, and ``src_frame_idx`` keeps the frame number in
    the original recording, which annotations use. ``channels``: extra per-person channels
    (``parallax.perception.channels``), run on each track at their own cadence.
    """
    from parallax.modules.reid.embedders import build_embedder
    from parallax.modules.reid.module import crop
    from parallax.perception.channels import run_channels
    from parallax.perception.pipeline import Perception
    from parallax.perception.video import Feed

    embedder = build_embedder("bundle" if appearance_dir else "histogram", appearance_dir)
    perception = Perception(settings.perception)
    channels = channels or []
    last_look: dict[tuple[str, str, int], float] = {}
    proxies: dict[str, dict[str, Any]] = {}
    sessions: list[list[dict[str, Any]]] = []
    t0 = time.time()
    n = 0
    for cams in sessions_of(settings):
        feeds = [Feed(c, settings.perception.sample_fps) for c in cams]
        writers = [ProxyWriter(Path(proxy_dir) / f"{Path(c.source).stem}.mp4", f.fps / f.step, proxy_width) if proxy_dir else None
                   for c, f in zip(cams, feeds)]
        frames = []
        pending = {i: f.read() for i, f in enumerate(feeds)}
        while live := {i: fr for i, fr in pending.items() if fr is not None}:
            i = min(live, key=lambda k: live[k].ts)
            fr = live[i]
            pending[i] = feeds[i].read()
            res = perception(fr)
            boxes = [o.bbox.as_list() for o in res.persons]
            embs = embedder.embed([crop(fr.image, b) for b in boxes]) if res.persons else np.zeros((0, 1), np.float32)
            # Stored on the recorder's clock, so changing a clock offset later never invalidates a cache.
            ts, idx = fr.recorded_ts, fr.frame_idx
            if writers[i] is not None:
                k = writers[i].write(fr.image)
                ts, idx = feeds[i].start_ts - feeds[i].clock_offset_s + k / writers[i].fps, k
            entry = {
                "camera_id": fr.camera_id, "frame_idx": idx, "src_frame_idx": fr.frame_idx, "ts": ts, "shape": tuple(fr.image.shape[:2]),
                "persons": [o.model_dump() for o in res.persons], "objects": [o.model_dump() for o in res.objects],
                "embs": np.asarray(embs, np.float16),
            }
            if channels:
                track_ids = [o.local_track_id for o in res.persons]
                chan_out = run_channels(channels, fr.camera_id, fr.ts, track_ids, boxes, fr.image, last_look)
                if chan_out:
                    entry["channels"] = chan_out
            frames.append(entry)
            n += 1
            if log_every and n % log_every == 0:
                print(f"  {n} frames, {time.time() - t0:.0f} s", flush=True)
        for c, f, w in zip(cams, feeds, writers):
            f.close()
            if w is not None:
                w.close()
                proxies[Path(c.source).stem] = {"file": w.path.name, "fps": w.fps, "frames": w.frames, "proxy_size": list(w.size or ()),
                                                "frame_size": list(w.source_size or ())}
        sessions.append(frames)
    meta = {
        "site": settings.site, "detector": settings.perception.detector, "fallback_detector": settings.perception.fallback_detector,
        "pose": settings.perception.pose, "sample_fps": settings.perception.sample_fps, "embedder": embedder.name,
        "appearance": appearance_version, "frames": n, "seconds": round(time.time() - t0, 1),
        "timezone": settings.timezone,
        "channels": {ch.name: {"model": ch.model, "every_s": ch.every_s} for ch in channels},
        "proxies": proxies,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump({"meta": meta, "sessions": sessions}, fh)
    return out


class PerceptionCache:
    """A loaded cache, indexed by camera and timestamp."""

    def __init__(self, path: str | Path):
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        self.path = str(path)
        self.meta: dict[str, Any] = data["meta"]
        self.sessions: list[list[dict[str, Any]]] = data["sessions"]
        # A cache names the site zone it was built in. Older caches recorded the builder's UTC offset
        # instead, and the oldest recorded neither; those were all built on Kaggle, which runs in UTC.
        tz = self.meta.get("timezone")
        offset = None if tz else float(self.meta.get("utc_offset_s", 0.0))
        self.index = {frame_key(f["camera_id"], f["ts"], offset, tz): f for s in self.sessions for f in s}
        # The fallbacks below compare cached times with live ones directly, which is only right when
        # the cache stores true Unix times, as every cache that names its zone does.
        self.by_frame: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.by_camera: dict[str, tuple[np.ndarray, list[dict[str, Any]]]] = {}
        if tz:
            per_cam: dict[str, list[dict[str, Any]]] = {}
            for s in self.sessions:
                for f in s:
                    self.by_frame.setdefault((f["camera_id"], int(f["frame_idx"])), []).append(f)
                    per_cam.setdefault(f["camera_id"], []).append(f)
            for cam, frames in per_cam.items():
                frames.sort(key=lambda f: f["ts"])
                self.by_camera[cam] = (np.array([f["ts"] for f in frames], np.float64), frames)
        self.current_embs: np.ndarray = np.zeros((0, 1), np.float32)
        # The cached frame being served, so consumers of the extra channels (face, SigLIP) read
        # the records of the same frame as perception.
        self.current_frame: Optional[dict[str, Any]] = None

    def get(self, camera_id: str, ts: float, frame_idx: Optional[int] = None) -> Optional[dict[str, Any]]:
        """The cached frame for this camera at this time.

        The exact time key is tried first. A recording rebuilt after the cache was made (for example
        concatenated again to cover a longer span) can report a slightly different frame rate, so its
        frame times drift from the cached ones by up to a few seconds over an hour while its frame
        numbers still match; the same frame number on the same camera close in time is the next
        choice. Last, the nearest cached frame within ``NEAREST_S`` covers a cache that holds fewer
        frames of a camera than the live feed samples."""
        f = self.index.get(frame_key(camera_id, ts))
        if f is not None or not self.by_camera:
            return f
        if frame_idx is not None:
            near = [c for c in self.by_frame.get((camera_id, int(frame_idx)), []) if abs(c["ts"] - ts) <= FRAME_MATCH_S]
            if near:
                return min(near, key=lambda c: abs(c["ts"] - ts))
        cam = self.by_camera.get(camera_id)
        if cam is None:
            return None
        times, frames = cam
        i = int(np.searchsorted(times, ts))
        best = min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - ts), default=None)
        return frames[best] if best is not None and abs(times[best] - ts) <= NEAREST_S else None


# How far apart in time a live frame and a cached frame with the same frame number may be and still
# be the same frame: well above the drift of a rebuilt recording, far below the gap between two
# recordings of one camera, whose frame numbers both start at zero.
FRAME_MATCH_S = 30.0
# How far the nearest cached frame may be from a live frame it stands in for.
NEAREST_S = 0.6


_LOADED: dict[str, PerceptionCache] = {}


def load_cache(path: str | Path) -> PerceptionCache:
    """One shared copy per path, so perception and the embedder read the same frame."""
    key = str(Path(path).resolve())
    if key not in _LOADED:
        _LOADED[key] = PerceptionCache(path)
    return _LOADED[key]


class CachedPerception:
    """Drop-in replacement for ``Perception`` that serves stored results for each frame."""

    def __init__(self, cache: PerceptionCache):
        self.cache = cache
        self.misses = 0

    def __call__(self, frame: Frame) -> PerceptionResult:
        f = self.cache.get(frame.camera_id, frame.recorded_ts, frame.frame_idx)
        if f is None:
            # The recording differs from the one the cache was built from (for example a new clip).
            self.misses += 1
            self.cache.current_embs = np.zeros((0, 1), np.float32)
            self.cache.current_frame = None
            return PerceptionResult(frame, [], [], {"cache_miss": 1.0})
        self.cache.current_embs = f["embs"]
        # Observations take the live frame's time and index, so tracklets, events and the activity log all
        # stay on this machine's clock whatever time zone built the cache.
        self.cache.current_frame = f
        persons = [Observation(**{**p, "ts": frame.ts, "frame_idx": frame.frame_idx}) for p in f["persons"]]
        objects = [ObjectObservation(**{**o, "ts": frame.ts, "frame_idx": frame.frame_idx}) for o in f.get("objects", [])]
        return PerceptionResult(frame, persons, objects, {"detect": 0.0, "track": 0.0, "pose": 0.0}, dict(f.get("channels") or {}))


class CachedEmbedder:
    """Appearance embeddings of the current frame, from the cache, for the people being embedded.

    ``owner`` is the Re-ID module, whose ``_due`` lists which people of the frame it embeds now.
    """

    can_embed_images = False  # it replays the cache, so it cannot embed an arbitrary photo

    def __init__(self, cache: PerceptionCache, calibration: Optional[dict[str, Any]] = None):
        self.cache = cache
        self.name = cache.meta["embedder"]
        self.calibration = calibration or {}
        self.owner = None

    def embed(self, crops: list) -> np.ndarray:
        embs = self.cache.current_embs
        rows = embs[self.owner._due] if self.owner is not None and len(embs) else embs
        if len(rows) != len(crops):
            raise RuntimeError("the perception cache and the live frame disagree on the people in view")
        return np.asarray(rows, np.float32)


def merge_caches(paths: list[str | Path], out_path: str | Path) -> dict[str, Any]:
    """Join caches of disjoint recordings of one site (for example one Kaggle run per day) into one.

    The caches must come from the same site, models, channels and sampling rate, and must not share a
    recording; frame keys are on each recording's own clock, so joining needs no time shift when the
    caches were built in the same time zone. Sessions are kept and put in time order."""
    loaded = []
    for p in paths:
        with open(p, "rb") as fh:
            loaded.append(pickle.load(fh))
    first = loaded[0]["meta"]
    same = ("site", "detector", "pose", "sample_fps", "embedder", "appearance", "utc_offset_s", "timezone", "channels")
    for d in loaded[1:]:
        diff = [k for k in same if d["meta"].get(k) != first.get(k)]
        if diff:
            raise ValueError(f"the caches differ in {diff}; build them with the same settings")
    proxies: dict[str, Any] = {}
    for d in loaded:
        shared = set(proxies) & set(d["meta"].get("proxies", {}))
        if shared:
            raise ValueError(f"the caches share recordings: {sorted(shared)[:3]}")
        proxies.update(d["meta"].get("proxies", {}))
    sessions = sorted((s for d in loaded for s in d["sessions"] if s), key=lambda s: s[0]["ts"])
    meta = {**first, "frames": sum(d["meta"]["frames"] for d in loaded), "seconds": round(sum(d["meta"]["seconds"] for d in loaded), 1),
            "proxies": proxies, "merged_from": [str(p) for p in paths]}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump({"meta": meta, "sessions": sessions}, fh)
    return meta
