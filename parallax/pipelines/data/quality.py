"""Stage 3: quality assessment.

This stage only measures. It never edits, trims or drops footage; the scores travel with the
release so that a reader (or a later filtering step) can decide what to do with them.

Measures per video:

* Blur: variance of the Laplacian of the grey image. A sharp image has strong second
  derivatives at edges, so a low variance means little edge energy, which usually means
  defocus or motion blur. The threshold is scene dependent, so the flag is advisory.
* Exposure: mean grey level and the fraction of sampled frames that are too dark or too
  bright on average.
* Frame gaps: consecutive container timestamps further apart than ``gap_factor`` times the
  nominal frame period, which indicates dropped frames from the recorder or the network.
* Frozen frames: runs of consecutive frames whose mean absolute difference (on a small grey
  thumbnail) stays below ``frozen_diff``, which is how a stalled RTSP feed usually looks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from parallax.pipelines.data.video import iter_frames


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _r(x: float) -> float:
    return round(float(x), 4)


def assess_video(path: str | Path, fps: float | None, cfg: dict[str, Any]) -> dict[str, Any]:
    sample_every = max(1, int(cfg.get("sample_every", 5)))
    blur_thr = float(cfg.get("blur_threshold", 60.0))
    dark, bright = float(cfg.get("dark_mean", 40.0)), float(cfg.get("bright_mean", 215.0))
    gap_factor = float(cfg.get("gap_factor", 1.5))
    frozen_diff = float(cfg.get("frozen_diff", 0.5))
    frozen_min_run = max(1, int(cfg.get("frozen_min_run", 3)))

    blur, means = [], []
    prev_small = None
    prev_ts = None
    gaps: list[float] = []
    run = 0
    frozen_runs = 0
    frozen_frames = 0
    n = 0
    period_ms = 1000.0 / fps if fps else None
    for idx, ts, frame in iter_frames(path):
        n += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if idx % sample_every == 0:
            blur.append(laplacian_variance(gray))
            means.append(float(gray.mean()))
        small = cv2.resize(gray, (64, max(1, int(64 * gray.shape[0] / max(1, gray.shape[1])))), interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32)
        if prev_small is not None:
            if float(np.abs(small - prev_small).mean()) < frozen_diff:
                run += 1
            else:
                if run >= frozen_min_run:
                    frozen_runs += 1
                    frozen_frames += run
                run = 0
        prev_small = small
        if period_ms and prev_ts is not None and ts > 0:
            delta = ts - prev_ts
            if delta > gap_factor * period_ms:
                gaps.append(delta / 1000.0)
        prev_ts = ts
    if run >= frozen_min_run:
        frozen_runs += 1
        frozen_frames += run

    if n == 0:
        return {"decoded_frames": 0, "flags": ["undecodable"]}
    b = np.asarray(blur)
    m = np.asarray(means)
    out = {
        "decoded_frames": n,
        "sampled_frames": int(b.size),
        "blur": {
            "laplacian_var_mean": _r(b.mean()),
            "laplacian_var_p10": _r(np.percentile(b, 10)),
            "frac_below_threshold": _r((b < blur_thr).mean()),
        },
        "exposure": {
            "mean_gray": _r(m.mean()),
            "frac_dark": _r((m < dark).mean()),
            "frac_bright": _r((m > bright).mean()),
        },
        "gaps": {"count": len(gaps), "max_gap_s": _r(max(gaps)) if gaps else 0.0},
        "frozen": {"runs": frozen_runs, "frames": frozen_frames, "frac": _r(frozen_frames / max(1, n - 1))},
    }
    flags = []
    if out["blur"]["frac_below_threshold"] > 0.5:
        flags.append("blurry")
    if out["exposure"]["frac_dark"] > 0.5:
        flags.append("underexposed")
    if out["exposure"]["frac_bright"] > 0.5:
        flags.append("overexposed")
    if gaps:
        flags.append("frame_gaps")
    if frozen_runs:
        flags.append("frozen_segments")
    out["flags"] = flags
    return out


def run_quality(manifest, ingest: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    cfg = manifest.stage_settings("quality")
    admitted = set(gate["admitted"])
    per_video: dict[str, Any] = {}
    for v in ingest["videos"]:
        if v.get("video_id") not in admitted:
            continue
        per_video[v["video_id"]] = assess_video(v["path"], (v.get("probe") or {}).get("fps"), cfg)
    flags: dict[str, int] = {}
    for q in per_video.values():
        for f in q.get("flags", []):
            flags[f] = flags.get(f, 0) + 1
    return {"settings": cfg, "videos": per_video, "flag_counts": dict(sorted(flags.items()))}
