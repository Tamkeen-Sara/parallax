"""Video feeds: recorded files replayed as cameras, or live RTSP streams."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from parallax.core.schemas import Camera
from parallax.core.sitetime import local, to_ts


@dataclass
class Frame:
    camera_id: str
    frame_idx: int
    ts: float
    image: np.ndarray
    source_fps: float
    sidecar: Optional[dict] = None  # ground truth for this frame, when the source provides it
    clock_offset_s: float = 0.0  # already added to ts; the camera's recorder clock read ts - clock_offset_s

    @property
    def recorded_ts(self) -> float:
        """The time on the camera's own clock, before the per-camera clock correction."""
        return self.ts - self.clock_offset_s


class Feed:
    """Reads one source and yields frames sampled at roughly ``sample_fps``.

    For a recorded file, the timestamp of each frame is the camera's start time plus the frame
    offset plus the camera's clock offset, so several recordings from different days and cameras
    replay on one consistent, corrected clock. Everything downstream (tracklets, cross-camera
    linking, events and the activity log) reads this corrected time. For an RTSP source, the
    timestamp is the wall clock at decode time and no offset applies.
    """

    def __init__(self, cam: Camera, sample_fps: float = 5.0):
        self.cam = cam
        self.sample_fps = sample_fps
        self.is_stream = "://" in cam.source
        self.cap = cv2.VideoCapture(cam.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source for {cam.camera_id}: {cam.source}")
        self.fps = cam.fps_override or self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.step = max(1, int(round(self.fps / max(0.1, sample_fps))))
        self.clock_offset_s = 0.0 if self.is_stream else float(cam.clock_offset_s or 0.0)
        recorded = to_ts(cam.start_time) if cam.start_time else (time.time() if self.is_stream else self._start_from_name())
        self.start_ts = recorded + self.clock_offset_s
        self.sidecar = self._load_sidecar()
        # A recorded file numbers its frames from 0, so a replay finds the same frames again. A live
        # stream has no first frame: counting from 0 at every connection gave a restarted server the
        # same frame numbers, and with them the same tracklet names, as the run before it, so new
        # people overwrote stored ones. A stream's frames are numbered on its own clock instead,
        # which never repeats.
        self.frame_idx = int(self.start_ts * self.fps) - 1 if self.is_stream else -1
        self.done = False

    def _start_from_name(self) -> float:
        stem = Path(self.cam.source).stem
        for part in stem.split("_"):
            try:
                return to_ts(datetime.strptime(part, "%Y%m%dT%H%M%S"))
            except ValueError:
                continue
        return time.time()

    def _load_sidecar(self) -> Optional[dict]:
        if self.is_stream:
            return None
        p = Path(self.cam.source).with_suffix(".json")
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError:
                return None
        return None

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps if self.n_frames else 0.0

    def next_ts(self) -> float:
        return self.start_ts + (self.frame_idx + self.step) / self.fps

    def read(self) -> Optional[Frame]:
        if self.done:
            return None
        # The skipped frames are only grabbed, not retrieved: grab still decodes them, which the codec
        # needs, but skips the colour conversion and copy, which made sampling a 4-megapixel recording
        # about three times slower than it needs to be.
        for _ in range(self.step - 1):
            self.frame_idx += 1
            if not self.cap.grab():
                self.done = True
                return None
        ok, img = self.cap.read()
        self.frame_idx += 1
        if not ok:
            self.done = True
            return None
        size = self.cam.frame_size
        if size and (img.shape[1], img.shape[0]) != tuple(size):
            img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_LINEAR)
        ts = time.time() if self.is_stream else self.start_ts + self.frame_idx / self.fps
        gt = None
        if self.sidecar is not None:
            gt = {
                "persons": self.sidecar.get("frames", {}).get(str(self.frame_idx), []),
                "objects": self.sidecar.get("objects", []),
            }
        return Frame(self.cam.camera_id, self.frame_idx, ts, img, self.fps, gt, self.clock_offset_s)

    def close(self) -> None:
        self.cap.release()


def merged_feeds(feeds: list[Feed]) -> Iterator[Frame]:
    """Yield frames from several feeds in timestamp order, so cameras stay synchronised."""
    pending: dict[int, Optional[Frame]] = {i: f.read() for i, f in enumerate(feeds)}
    while True:
        live = {i: fr for i, fr in pending.items() if fr is not None}
        if not live:
            return
        i = min(live, key=lambda k: live[k].ts)
        yield live[i]
        pending[i] = feeds[i].read()


def group_sessions(cameras: list[Camera], sample_fps: float = 5.0, gap_s: float = 120.0) -> list[list[Camera]]:
    """Recordings grouped into playback sessions, in time order.

    A session is a run of recordings on one day with no stretch longer than ``gap_s`` seconds
    without footage. Its recordings play together, synchronised; between sessions the clock jumps
    over the gap. A site recorded continuously gives one session per day; one recorded in short
    clips spread over the day (MEVA) gives one session per group of clips, so only the recordings
    of one group are open at a time. Live streams form one session.
    """
    spans = []
    live: list[Camera] = []
    for c in cameras:
        f = Feed(c, sample_fps)
        if f.is_stream:
            live.append(c)
        else:
            spans.append((f.start_ts, f.start_ts + f.duration, c))
        f.close()
    sessions: list[list[Camera]] = []
    end, day = None, None
    for start, stop, c in sorted(spans, key=lambda s: s[0]):
        d = local(start).strftime("%Y-%m-%d")
        if end is None or d != day or start - end > gap_s:
            sessions.append([])
            end, day = stop, d
        sessions[-1].append(c)
        end = max(end, stop)
    # Within a session the site file's order is kept: frames with equal times are taken in that
    # order, so replays stay identical to those made before sessions were split at gaps.
    order = {id(c): i for i, c in enumerate(cameras)}
    sessions = [sorted(s, key=lambda c: order[id(c)]) for s in sessions]
    return sessions + ([live] if live else [])
