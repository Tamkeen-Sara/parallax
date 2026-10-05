"""Stage 4: task-oriented restoration hook.

Restoration is judged by what it does for the downstream task, not by how the picture looks.
A low-light enhancer that makes frames prettier but lowers detection recall or Re-ID mAP is a
regression. So each method is a ``Restorer`` with the same interface, and
``run_restoration_bakeoff`` scores every candidate by the gain it gives a downstream scoring
function (for example detection recall on a labelled clip, or Re-ID rank-1 on enhanced crops)
relative to doing nothing.

The original file is never replaced. An enhanced copy is written next to the release with a
JSON label that records the source hash, the method, its parameters and the output hash.

Implemented methods:

* ``none``: the identity. It is the reference every other method must beat.
* ``clahe_lowlight``: contrast limited adaptive histogram equalisation on the L channel of
  the LAB colour space, with an optional gamma lift for very dark frames. It is a cheap,
  classical low-light baseline; learned enhancers and deblurring models plug in as new
  ``Restorer`` subclasses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np

from parallax.pipelines.data.common import sha256_file, write_json
from parallax.pipelines.data.video import iter_frames


class Restorer(ABC):
    name: str = "base"

    def __init__(self, **params: Any):
        self.params = params

    @abstractmethod
    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return an enhanced copy of one BGR frame. Must not modify the input in place."""

    def describe(self) -> dict[str, Any]:
        return {"method": self.name, "params": dict(sorted(self.params.items()))}


class NoRestorer(Restorer):
    name = "none"

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        return frame_bgr


class ClaheLowLight(Restorer):
    name = "clahe_lowlight"

    def __init__(self, clip_limit: float = 2.0, tile_grid: int = 8, gamma_below_mean: float = 60.0, gamma: float = 0.7):
        super().__init__(clip_limit=clip_limit, tile_grid=tile_grid, gamma_below_mean=gamma_below_mean, gamma=gamma)
        self._clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
        self._lut = (np.clip(((np.arange(256) / 255.0) ** float(gamma)) * 255.0, 0, 255)).astype(np.uint8)
        self._gamma_below = float(gamma_below_mean)

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        if float(l.mean()) < self._gamma_below:
            l = cv2.LUT(l, self._lut)
        l = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


RESTORERS: dict[str, type[Restorer]] = {"none": NoRestorer, "clahe_lowlight": ClaheLowLight}


def make_restorer(method: str, params: dict[str, Any] | None = None) -> Restorer:
    if method not in RESTORERS:
        raise ValueError(f"unknown restoration method '{method}', expected one of {sorted(RESTORERS)}")
    return RESTORERS[method](**(params or {}))


def restore_video(src: str | Path, dst: str | Path, restorer: Restorer, fps: float) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for _idx, _ts, frame in iter_frames(src):
            out = restorer.apply(frame)
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps or 25.0, (w, h))
            writer.write(out)
    finally:
        if writer is not None:
            writer.release()
    return dst


def run_restore(manifest, work: Path, ingest: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    cfg = manifest.stage_settings("restore")
    restorer = make_restorer(cfg.get("method", "none"), cfg.get("params") or {})
    admitted = set(gate["admitted"])
    outputs: dict[str, Any] = {}
    for v in ingest["videos"]:
        vid = v.get("video_id")
        if vid not in admitted:
            continue
        if restorer.name == "none":
            outputs[vid] = {"method": "none", "source_sha256": v["sha256"], "path": None}
            continue
        dst = work / "restored" / f"{vid}__{restorer.name}.mp4"
        restore_video(v["path"], dst, restorer, (v.get("probe") or {}).get("fps") or 25.0)
        label = {
            **restorer.describe(),
            "derived": True,
            "source_video_id": vid,
            "source_sha256": v["sha256"],
            "output_sha256": sha256_file(dst),
            "note": "Enhanced copy for task-oriented evaluation. The original file is unchanged and remains the reference.",
        }
        write_json(dst.with_suffix(".label.json"), label)
        outputs[vid] = {**label, "path": str(dst.relative_to(work))}
    return {"settings": restorer.describe(), "videos": outputs}


def run_restoration_bakeoff(
    frames: Sequence[np.ndarray],
    restorers: Iterable[Restorer],
    downstream: Callable[[list[np.ndarray]], float],
) -> dict[str, Any]:
    """Score each restorer by the change it causes in a downstream metric (higher is better).

    ``downstream`` receives the restored frames and returns a task score, such as detection
    recall against labels or Re-ID rank-1. The result lists each method's score and its gain
    over ``none``; the winner is the method with the largest positive gain, or ``none`` if no
    method helps.
    """
    frames = list(frames)
    baseline = float(downstream([f.copy() for f in frames]))
    results = {"none": {"score": baseline, "gain": 0.0}}
    for r in restorers:
        if r.name == "none":
            continue
        s = float(downstream([r.apply(f) for f in frames]))
        results[r.name] = {"score": s, "gain": s - baseline, "params": r.describe()["params"]}
    winner = max(results, key=lambda k: (results[k]["gain"], k == "none"))
    if results[winner]["gain"] <= 0:
        winner = "none"
    return {"baseline": baseline, "methods": results, "winner": winner}
