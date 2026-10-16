"""Replay Module 1 over a stored perception cache and count fall flags per camera-hour.

The perception cache (``parallax perception cache``) holds every sampled frame's people, tracks
and keypoints, so Module 1 can be replayed on a laptop without video decoding, a GPU or the
reasoning agent. Each frame goes through ``AnomalyModule.on_frame`` (Tier 1) and
``due_second_looks`` (Tier 2) in the same order as the live runtime. Neither CHIRLA nor the
CUHK Avenue test videos contain a fall, so on the campus site every fall flag is a false alarm.

For each Tier 2 specialist given (``rule`` for the built-in rule, or a bundle folder) the script
reports, per camera and in total: Tier 1 fall flags, how Tier 2 resolved them (confirmed, closed
as normal, escalated to the agent) and the false flags per camera-hour at each stage.

Usage, from the repository root::

    python scripts/module1/replay_fall_flags.py runs/campus_smoke.yaml rule artifacts/anomaly/fall/<version> \\
        [--out runs/module1/campus_fall_flags.json]
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

from parallax.core.config import load_settings
from parallax.core.schemas import ObjectObservation, Observation
from parallax.modules.anomaly.module import AnomalyModule
from parallax.modules.base import FrameContext


class _Log:
    def append(self, *args, **kwargs) -> None:
        return None


def replay(settings, sessions: list, bundle_dir: Optional[Path]) -> dict:
    ctx = SimpleNamespace(settings=settings, log=_Log(), store=None, bundle_dir=lambda module, component: bundle_dir)
    m = AnomalyModule()
    m.load(ctx)
    frames: Counter = Counter()
    events = []
    for frames_of_session in sessions:
        last_ts = 0.0
        for f in frames_of_session:
            frames[f["camera_id"]] += 1
            h, w = f["shape"]
            fc = FrameContext(
                f["camera_id"], f["frame_idx"], f["ts"], np.empty((h, 1, 1), np.uint8),
                [Observation.model_validate(p) for p in f["persons"]], [ObjectObservation.model_validate(o) for o in f["objects"]],
            )
            events += [e for e in m.on_frame(fc) if e.kind == "fall"]
            m.due_second_looks(f["ts"])
            last_ts = f["ts"]
        m.due_second_looks(last_ts + 60)
    fps = settings.perception.sample_fps
    hours = {cam: n / fps / 3600 for cam, n in frames.items()}
    per_cam: dict = defaultdict(Counter)
    for e in events:
        per_cam[e.camera_id]["tier1"] += 1
        per_cam[e.camera_id][e.status.value] += 1
    out = {"specialist": m.fall.name, "cameras": {}, "flags": [
        {"camera_id": e.camera_id, "ts": e.ts_start, "frame_idx": e.frame_idx, "local_track_id": e.payload.get("local_track_id"),
         "status": e.status.value, "score": e.score, **{k: e.payload.get(k) for k in ("torso_angle_deg", "aspect", "hip_drop", "seconds_since_upright")}}
        for e in events
    ]}
    total = Counter()
    for cam in sorted(hours):
        c = per_cam[cam]
        total.update(c)
        out["cameras"][cam] = _rates(c, hours[cam])
    out["all"] = _rates(total, sum(hours.values()))
    return out


def _rates(c: Counter, hours: float) -> dict:
    not_closed = c["tier1"] - c["closed_normal"]
    return {
        "camera_hours": round(hours, 3),
        "tier1_flags": c["tier1"],
        "confirmed": c["confirmed"],
        "closed_normal": c["closed_normal"],
        "escalated": c["escalated"],
        "tier1_flags_per_hour": round(c["tier1"] / hours, 1) if hours else None,
        "after_tier2_per_hour": round(not_closed / hours, 1) if hours else None,
        "confirmed_alerts_per_hour": round(c["confirmed"] / hours, 1) if hours else None,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", type=Path, help="site file whose perception.cache points at the cache")
    ap.add_argument("specialists", nargs="+", help="'rule' or bundle folders")
    ap.add_argument("--out", type=Path, default=Path("runs/module1/campus_fall_flags.json"))
    a = ap.parse_args()
    settings = load_settings(a.site)
    with open(settings.perception.cache, "rb") as fh:
        sessions = pickle.load(fh)["sessions"]
    results = [replay(settings, sessions, None if s == "rule" else Path(s)) for s in a.specialists]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2))
    for r in results:
        print(r["specialist"])
        for cam, v in {**r["cameras"], "all": r["all"]}.items():
            print(f"  {cam:6s} {v['camera_hours']:6.3f} h  tier1 {v['tier1_flags']:4d} ({v['tier1_flags_per_hour']}/h)  "
                  f"confirmed {v['confirmed']:3d}  escalated {v['escalated']:3d}  closed {v['closed_normal']:3d}  "
                  f"after Tier 2 {v['after_tier2_per_hour']}/h  confirmed {v['confirmed_alerts_per_hour']}/h")
    print(f"written to {a.out}")
