"""One command for a long campus video (plan task 1.13).

``parallax campus run`` takes a video of 7 to 60 minutes through the labelling pipeline in windows.
Frames are decoded as a stream and sampled at the site's rate, nothing is extracted to disk, and the
footage folder is only read. Each window is a full run of ``annotate auto`` into its own folder, so a
stopped run continues from the first window that is not finished. Before it starts, it checks the
output folder against the footage guard, checks free disk space, and prints how long the run will
take from a rate measured on this machine, not a guess.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import yaml

from parallax.core.config import load_settings
from parallax.core.footage import FootageGuard
from parallax.pipelines.annotation.auto import AutoError, AutoOptions, run_auto

STATE_FILE = "campus_run.json"
RATES_FILE = "rates.json"
# Evidence thumbnails and clips written per minute of footage, measured on the first campus slice and rounded up.
DISK_MB_PER_MINUTE = 25.0
DISK_MARGIN = 1.25


class CampusRunError(RuntimeError):
    pass


@dataclass
class Plan:
    video: str
    camera_id: str
    duration_s: float
    sample_fps: float
    window_s: float
    windows: list[tuple[float, float]]
    frames: int
    disk_needed_mb: float
    disk_free_mb: float
    seconds_per_frame: Optional[float]
    estimate_s: Optional[float]

    def lines(self) -> list[str]:
        mins = self.duration_s / 60
        out = [f"Video: {Path(self.video).name}, {mins:.1f} minutes, camera {self.camera_id}",
               f"Sampled at {self.sample_fps} frames per second: {self.frames} frames in {len(self.windows)} windows of {self.window_s / 60:.0f} minutes",
               f"Disk: about {self.disk_needed_mb:.0f} MB needed, {self.disk_free_mb:.0f} MB free"]
        if self.estimate_s is None:
            out.append("Time: no rate has been measured on this machine yet; it is measured on the first window and written to rates.json")
        else:
            out.append(f"Time: about {self.estimate_s / 60:.0f} minutes at the measured {self.seconds_per_frame:.2f} seconds per frame (all stages)")
        return out


def video_duration_s(path: str | Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    finally:
        cap.release()
    if fps <= 0 or n <= 0:
        raise CampusRunError(f"cannot read the length of {path}: the file is missing or not a video")
    return float(n / fps)


def split_windows(duration_s: float, window_s: float, start_s: float = 0.0, end_s: Optional[float] = None) -> list[tuple[float, float]]:
    stop = min(duration_s, end_s) if end_s else duration_s
    if stop <= start_s:
        raise CampusRunError("the window to run is empty: check --start-s and --end-s against the video length")
    edges = []
    t = start_s
    while t < stop - 1e-6:
        edges.append((t, min(stop, t + window_s)))
        t += window_s
    return edges


def load_rates(out: Path) -> dict[str, Any]:
    p = out / RATES_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def make_plan(video: str, camera_id: str, base_site: str, out: Path, window_s: float, sample_fps: Optional[float],
              start_s: float = 0.0, end_s: Optional[float] = None, free_mb: Optional[float] = None) -> Plan:
    settings = load_settings(base_site)
    fps = float(sample_fps or settings.perception.sample_fps)
    duration = video_duration_s(video)
    windows = split_windows(duration, window_s, start_s, end_s)
    span = sum(b - a for a, b in windows)
    frames = int(span * fps)
    free = free_mb if free_mb is not None else shutil.disk_usage(out.parent if out.parent.exists() else Path.cwd()).free / 1e6
    rate = load_rates(out).get("seconds_per_frame")
    return Plan(video, camera_id, duration, fps, window_s, windows, frames, span / 60 * DISK_MB_PER_MINUTE * DISK_MARGIN, float(free),
                float(rate) if rate else None, frames * float(rate) if rate else None)


def check_plan(plan: Plan, out: Path) -> None:
    """Refuse before any work starts: output inside the footage folder, or not enough disk."""
    FootageGuard.for_roots([Path(plan.video).parent]).check_output(out)
    if plan.disk_free_mb < plan.disk_needed_mb:
        raise CampusRunError(f"not enough disk space: about {plan.disk_needed_mb:.0f} MB needed in {out}, {plan.disk_free_mb:.0f} MB free")


def write_run_site(base_site: str, video: str, camera_id: str, out: Path, start_time: Optional[str]) -> Path:
    """A site file for this video, copied from the base site so every model setting is the same."""
    raw = yaml.safe_load(Path(base_site).read_text(encoding="utf-8")) or {}
    cam = {"camera_id": camera_id, "name": camera_id, "location": camera_id, "site": raw.get("site", "campus"), "source": str(video)}
    if start_time:
        cam["start_time"] = start_time
    raw["cameras"] = [cam]
    path = out / "site.yaml"
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def _read_state(out: Path) -> dict[str, Any]:
    p = out / STATE_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _write_state(out: Path, state: dict[str, Any]) -> None:
    (out / STATE_FILE).write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")


def run_campus(video: str, out: Path, base_site: str, camera_id: str = "cr01", window_s: float = 600.0,
               sample_fps: Optional[float] = None, start_s: float = 0.0, end_s: Optional[float] = None,
               start_time: Optional[str] = None, vlm_base_url: Optional[str] = None, vlm_model: Optional[str] = None,
               say: Callable[[str], None] = print, runner: Callable[[AutoOptions], dict[str, Any]] = run_auto) -> dict[str, Any]:
    """Run every window that is not finished. Returns the state, with one timing row per window and stage."""
    out = Path(out)
    plan = make_plan(video, camera_id, base_site, out, window_s, sample_fps, start_s, end_s)
    check_plan(plan, out)
    for line in plan.lines():
        say(line)
    site = write_run_site(base_site, video, camera_id, out, start_time)
    key = {"video": str(video), "window_s": window_s, "sample_fps": plan.sample_fps, "start_s": start_s, "end_s": end_s}
    state = _read_state(out)
    if state.get("key") != key:
        state = {"key": key, "done": {}}
    total_frames = total_s = 0.0
    for i, (a, b) in enumerate(plan.windows):
        name = f"w{i:03d}"
        if name in state["done"]:
            say(f"{name} {a:.0f} to {b:.0f} s: already done, skipped")
            continue
        say(f"{name} {a:.0f} to {b:.0f} s: running")
        t0 = time.time()
        try:
            manifest = runner(AutoOptions(site=str(site), out=out / "windows" / name, start_s=a, end_s=b, sample_fps=plan.sample_fps,
                                          vlm_base_url=vlm_base_url, vlm_model=vlm_model))
        except AutoError as e:
            raise CampusRunError(f"{name} stopped: {e}") from e
        secs = float(manifest.get("seconds") or (time.time() - t0))
        frames = int(manifest.get("frames_processed") or 0)
        state["done"][name] = {"window_s": [a, b], "seconds": round(secs, 1), "frames": frames,
                               "stages": {s["stage"]: s.get("seconds") for s in manifest.get("stages", []) if "stage" in s},
                               "counts": manifest.get("counts", {})}
        _write_state(out, state)
        total_frames += frames
        total_s += secs
        say(f"{name} done in {secs / 60:.1f} minutes, {frames} frames")
    if total_frames:
        rates = {"seconds_per_frame": round(total_s / total_frames, 3), "measured_on": time.strftime("%Y-%m-%d"), "frames": int(total_frames)}
        (out / RATES_FILE).write_text(json.dumps(rates, indent=1), encoding="utf-8")
    state["finished"] = len(state["done"]) == len(plan.windows)
    _write_state(out, state)
    return state


def timing_table(state: dict[str, Any]) -> list[str]:
    """A plain text table of seconds per stage for each finished window."""
    stages: list[str] = []
    for w in state.get("done", {}).values():
        for s in w.get("stages", {}):
            if s not in stages:
                stages.append(s)
    rows = ["window  " + "  ".join(f"{s[:18]:>18}" for s in stages) + "  total_s"]
    for name, w in sorted(state.get("done", {}).items()):
        rows.append(f"{name}    " + "  ".join(f"{(w['stages'].get(s) or 0):>18}" for s in stages) + f"  {w['seconds']}")
    return rows
