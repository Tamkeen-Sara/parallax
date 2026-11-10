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
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.core.schemas import ObjectObservation, Observation
from parallax.perception.pipeline import PerceptionResult
from parallax.perception.video import Frame


def frame_key(camera_id: str, ts: float, utc_offset_s: Optional[float] = None) -> tuple[str, str]:
    """Camera and the footage's wall-clock time, to the hundredth of a second.

    Recording start times carry no time zone, so a Kaggle machine (UTC) and a laptop in Pakistan
    (UTC+5) turn the same start time into Unix times five hours apart. The wall-clock reading of
    each frame, in the time zone of the machine that computed ``ts``, is the same on both, so
    frames are matched on that. ``utc_offset_s`` is that machine's offset; None means this one.
    """
    ts = round(float(ts), 2)
    t = dt.datetime.fromtimestamp(ts) if utc_offset_s is None else dt.datetime(1970, 1, 1) + dt.timedelta(seconds=ts + utc_offset_s)
    return camera_id, t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{round(t.microsecond / 10000) % 100:02d}"


def _local_utc_offset_s() -> float:
    return float(time.localtime().tm_gmtoff)


def sessions_of(settings) -> list[list]:
    """Recordings grouped by recording day, in day order, as the live runtime plays them."""
    from parallax.perception.video import Feed

    groups: dict[str, list] = defaultdict(list)
    for c in settings.cameras:
        f = Feed(c, settings.perception.sample_fps)
        groups[dt.datetime.fromtimestamp(f.start_ts).strftime("%Y-%m-%d")].append(c)
        f.close()
    return [groups[k] for k in sorted(groups)]


def build_cache(settings, out_path: str | Path, appearance_dir: Optional[Path] = None, appearance_version: Optional[str] = None, log_every: int = 500) -> Path:
    """Run perception and the appearance embedder over every recording of a site and store it."""
    from parallax.modules.reid.embedders import build_embedder
    from parallax.modules.reid.module import crop
    from parallax.perception.pipeline import Perception
    from parallax.perception.video import Feed, merged_feeds

    embedder = build_embedder("bundle" if appearance_dir else "histogram", appearance_dir)
    perception = Perception(settings.perception)
    sessions: list[list[dict[str, Any]]] = []
    t0 = time.time()
    n = 0
    for cams in sessions_of(settings):
        feeds = [Feed(c, settings.perception.sample_fps) for c in cams]
        frames = []
        for fr in merged_feeds(feeds):
            res = perception(fr)
            embs = embedder.embed([crop(fr.image, o.bbox.as_list()) for o in res.persons]) if res.persons else np.zeros((0, 1), np.float32)
            frames.append({
                # Stored on the recorder's clock, so changing a clock offset later never invalidates a cache.
                "camera_id": fr.camera_id, "frame_idx": fr.frame_idx, "ts": fr.recorded_ts, "shape": tuple(fr.image.shape[:2]),
                "persons": [o.model_dump() for o in res.persons], "objects": [o.model_dump() for o in res.objects],
                "embs": np.asarray(embs, np.float16),
            })
            n += 1
            if log_every and n % log_every == 0:
                print(f"  {n} frames, {time.time() - t0:.0f} s", flush=True)
        for f in feeds:
            f.close()
        sessions.append(frames)
    meta = {
        "site": settings.site, "detector": settings.perception.detector, "fallback_detector": settings.perception.fallback_detector,
        "pose": settings.perception.pose, "sample_fps": settings.perception.sample_fps, "embedder": embedder.name,
        "appearance": appearance_version, "frames": n, "seconds": round(time.time() - t0, 1),
        "utc_offset_s": _local_utc_offset_s(),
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
        # Caches written before the offset was recorded were all built on Kaggle, which runs in UTC.
        offset = float(self.meta.get("utc_offset_s", 0.0))
        self.index = {frame_key(f["camera_id"], f["ts"], offset): f for s in self.sessions for f in s}
        self.current_embs: np.ndarray = np.zeros((0, 1), np.float32)

    def get(self, camera_id: str, ts: float) -> Optional[dict[str, Any]]:
        return self.index.get(frame_key(camera_id, ts))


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
        f = self.cache.get(frame.camera_id, frame.recorded_ts)
        if f is None:
            # The recording differs from the one the cache was built from (for example a new clip).
            self.misses += 1
            self.cache.current_embs = np.zeros((0, 1), np.float32)
            return PerceptionResult(frame, [], [], {"cache_miss": 1.0})
        self.cache.current_embs = f["embs"]
        # Observations take the live frame's time, so tracklets, events and the activity log all
        # stay on this machine's clock whatever time zone built the cache.
        persons = [Observation(**{**p, "ts": frame.ts}) for p in f["persons"]]
        objects = [ObjectObservation(**{**o, "ts": frame.ts}) for o in f.get("objects", [])]
        return PerceptionResult(frame, persons, objects, {"detect": 0.0, "track": 0.0, "pose": 0.0})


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
