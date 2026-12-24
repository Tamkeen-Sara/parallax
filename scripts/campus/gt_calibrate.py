"""Calibrate Module 2's thresholds for a campus site on the annotated ground truth clips.

The site's thresholds came from the CHIRLA dataset, where people walk; in a classroom, seated
people seen from the front at low resolution look much more alike to the appearance model, so a
CHIRLA threshold accepts far too many matches. This script measures the campus case directly:

1. Each annotated 30 second clip (5 frames a second) is read from the work area. Clips that are
   not there yet are cut from the recordings with the same cutter as the ground truth clips
   (``parallax.pipelines.gt.clips.write_clip``). The footage share is only read, and the files read
   from it are checked to be unchanged afterwards.
2. The site's own perception (detector, tiles, tracker, pose) runs on every frame, then the face
   channel, and every detected person is given the annotated identity of the ground truth box it
   overlaps (one to one, intersection over union at least 0.5). Identities are prefixed with the
   clip id, so people of different clips never share an identity.
3. The real Module 2 builds tracklets from these frames exactly as on the live path, with the
   production appearance bundle and the gait bundle.
4. ``parallax.modules.reid.calibrate.calibrate`` chooses the accept and reject thresholds, the
   ambiguity margin, the camera normalisation and the face weight by replaying the gallery's
   decisions over the labelled tracklets. The same replay with the thresholds in use before is
   reported beside it.

These are within clip identities only: a person's tracklets are compared with each other inside
one clip, and with everyone else in all clips. It is a first campus calibration, not an evaluation
result, and its numbers must not be reported as one.

    python scripts/campus/gt_calibrate.py --site configs/sites/campus_gpu.yaml --out runs/calibration/campus_gpu_gt.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.sitetime import zone_of  # noqa: E402

FPS = 5.0
IOU = 0.5
SHARE = Path("//10.3.16.75/mfrazabsds23")

# Each clip: where its frames come from, the camera and the on-screen time of its first frame
# (docs/gt/ASSIGNMENTS_v1.md). "clip" is an already cut 5 frames a second clip; "local" and "share"
# are recordings to cut from, with the time of their first frame.
CLIPS = [
    {"item": "D001", "camera_id": "cr01", "start": "2026-09-17T09:30:06", "clip": "runs/gt/clips/D001.mp4"},
    {"item": "D002", "camera_id": "cr04", "start": "2026-09-17T10:01:06",
     "local": "data/Footage/campus_gpu_cr04_20260917_0930_1131.mp4", "source_start": "2026-09-17T09:30:00"},
    {"item": "D004", "camera_id": "cr05", "start": "2026-09-17T14:33:21",
     "share": "CR # 5/September/17 Sep 2026/ch14_20260917143236.mp4", "source_start": "2026-09-17T14:32:36"},
    {"item": "D006", "camera_id": "cr02", "start": "2026-09-18T10:01:50", "clip": "runs/gt/clips/D006.mp4"},
]


def say(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def read_gt(zip_path: Path) -> dict[int, list[tuple[str, np.ndarray]]]:
    """Person boxes per frame of a CVAT 1.1 video export, task or job, as (local id, box)."""
    with zipfile.ZipFile(zip_path) as zf:
        x = ET.fromstring(zf.read("annotations.xml"))
    frames: dict[int, list] = defaultdict(list)
    for tr in x.findall("track"):
        if tr.get("label") != "person":
            continue
        pid = f"t{tr.get('id')}"
        for b in tr.findall("box"):
            if b.get("outside") == "1":
                continue
            attrs = {a.get("name"): (a.text or "") for a in b.findall("attribute")}
            if attrs.get("local_id"):
                pid = f"l{attrs['local_id']}"
            frames[int(b.get("frame"))].append((pid, np.array([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])))
    return dict(frames)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def label(persons: list, gt: list) -> int:
    """Give each detected person the annotated id of the box it overlaps; returns how many matched."""
    from scipy.optimize import linear_sum_assignment

    if not persons or not gt:
        return 0
    m = iou_matrix(np.stack([g[1] for g in gt]), np.array([[o.bbox.x1, o.bbox.y1, o.bbox.x2, o.bbox.y2] for o in persons]))
    r, c = linear_sum_assignment(-m)
    n = 0
    for i, j in zip(r, c):
        if m[i, j] >= IOU:
            persons[j].gt_identity = gt[i][0]
            n += 1
    return n


def file_state(p: Path) -> tuple[int, float]:
    st = p.stat()
    return st.st_size, st.st_mtime


def ensure_clip(spec: dict[str, Any], clips_dir: Path, tz) -> Path:
    """The 5 frames a second clip of one item, cut into the work area if it is not there yet."""
    from parallax.core.footage import FootageGuard
    from parallax.pipelines.gt.clips import Source, write_clip

    if "clip" in spec:
        return ROOT / spec["clip"]
    dest = clips_dir / f"{spec['item']}.mp4"
    if dest.exists():
        return dest
    clips_dir.mkdir(parents=True, exist_ok=True)
    start = datetime.fromisoformat(spec["start"]).replace(tzinfo=tz).timestamp()
    src_start = datetime.fromisoformat(spec["source_start"]).replace(tzinfo=tz).timestamp()
    offset = start - src_start
    if "share" in spec:
        FootageGuard.for_roots([SHARE]).check_output(dest)
        root, rel = SHARE, spec["share"]
    else:
        root, rel = ROOT, spec["local"]
    before = file_state(root / rel)
    n = write_clip([(Source(spec["item"], rel, src_start, offset + 31.0), offset, offset + 30.0)], root, dest, fps=FPS)
    if file_state(root / rel) != before:
        raise SystemExit(f"the source file {rel} changed while it was read")
    say(f"{spec['item']}: cut {n} frames from {rel} at {offset:.1f} s into {dest}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="configs/sites/campus_gpu.yaml")
    ap.add_argument("--gt", default="data/Annotated GT")
    ap.add_argument("--work", default="work/gt_calib")
    ap.add_argument("--out", default="runs/calibration/campus_gpu_gt.json")
    ap.add_argument("--chunk-seconds", type=float, default=8.0,
                    help="Cut each stay into chunks this long, so a seated person gives several tracklets to compare")
    ap.add_argument("--items", nargs="+", default=[c["item"] for c in CLIPS])
    args = ap.parse_args()

    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.core.eventlog import EventLog
    from parallax.modules.base import FrameContext
    from parallax.modules.reid.calibrate import calibrate, save, simulate
    from parallax.modules.reid.module import ReIDModule
    from parallax.perception.channels import SFACE, YUNET, FaceChannel, fetch, run_channels
    from parallax.perception.pipeline import Perception
    from parallax.perception.video import Frame

    import cv2

    settings = load_settings(args.site)
    site_log = EventLog(settings.store.eventlog_path)
    tz = zone_of(settings.timezone)
    work = ROOT / args.work
    clips_dir = work / "clips"
    specs = [c for c in CLIPS if c["item"] in args.items]
    paths = {c["item"]: ensure_clip(c, clips_dir, tz) for c in specs}

    # A throwaway store: nothing of this run is kept but the thresholds.
    tmp = work / "store"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    settings.store.url = f"sqlite:///{tmp.as_posix()}/p.db"
    settings.store.evidence_dir = str(tmp / "evidence")
    settings.store.eventlog_path = str(tmp / "log.jsonl")
    settings.allow_standins = sorted({*settings.allow_standins, "store:sqlite"})
    settings.perception.cache = None
    settings.perception.sample_fps = FPS
    settings.reid.site_calibration = None
    settings.reid.max_tracklet_seconds = args.chunk_seconds
    settings.reid.consolidate_every_seconds = 0.0
    ctx = Context.from_settings(settings)
    site_log.append("gt_calibration_start", "reid", {"site_id": settings.site, "items": args.items, "chunk_seconds": args.chunk_seconds})

    perception = Perception(settings.perception)
    face = FaceChannel(fetch(YUNET, ROOT / "models/channels"), fetch(SFACE, ROOT / "models/channels"), every_s=0.4)
    reid = ReIDModule()
    reid.load(ctx)
    collected = []
    reid.listeners.append(collected.append)
    stats: dict[str, dict[str, int]] = {}
    for spec in sorted(specs, key=lambda c: c["start"]):
        item, cam = spec["item"], spec["camera_id"]
        gt = read_gt(ROOT / args.gt / f"{item}.zip")
        start = datetime.fromisoformat(spec["start"]).replace(tzinfo=tz).timestamp()
        cap = cv2.VideoCapture(str(paths[item]))
        last_look: dict = {}
        i = det = matched = 0
        t0 = time.time()
        ts = start
        while True:
            ok, img = cap.read()
            if not ok:
                break
            ts = start + i / FPS
            fr = Frame(cam, i, ts, img, FPS)
            res = perception(fr)
            det += len(res.persons)
            matched += label(res.persons, [(f"{item}:{p}", b) for p, b in gt.get(i, [])])
            chans = run_channels([face], cam, ts, [o.local_track_id for o in res.persons], [o.bbox.as_list() for o in res.persons], img, last_look)
            reid.on_frame(FrameContext(cam, i, ts, img, res.persons, res.objects, channels=chans))
            i += 1
        cap.release()
        reid.flush(ts + 60.0)
        n_gt = sum(len(v) for v in gt.values())
        stats[item] = {"frames": i, "gt_boxes": n_gt, "detections": det, "matched": matched}
        say(f"{item}: {i} frames, {det} detections, {matched} of {n_gt} annotated boxes matched, {time.time() - t0:.0f} s")

    labelled = [t for t in collected if t.record.gt_identity]
    # Kept in the work area (never committed), so the calibration can be studied again without
    # running perception; the vectors stay on the lab machine.
    import pickle

    with open(work / "tracklets.pkl", "wb") as fh:
        pickle.dump(labelled, fh)
    with_face = sum(1 for t in labelled if getattr(t, "face", None) is not None)
    say(f"tracklets {len(collected)}, labelled {len(labelled)}, with a face vector {with_face}")
    gallery = reid.gallery
    before_cal = {"tau_accept": gallery.tau_accept, "tau_reject": gallery.tau_reject, "margin_ambiguous": gallery.margin,
                  "camera_norm_lambda": gallery.lam, "face_weight_max": gallery.face_weight_max}
    before = simulate(gallery, labelled, before_cal, wrong_cost=float(settings.reid.calibration_wrong_cost))
    cal = calibrate(gallery, labelled)
    after_cal = {k: cal[k] for k in ("tau_accept", "tau_reject", "margin_ambiguous", "camera_norm_lambda", "face_weight_max")}
    gallery.face_weight_max = cal["face_weight_max"]
    after = simulate(gallery, labelled, after_cal, wrong_cost=float(settings.reid.calibration_wrong_cost))
    cal.update({
        "embedder": reid.embedder.name, "gait": reid.gait.name, "site_id": settings.site,
        "calibrated_on": [f"{c['item']} ({c['camera_id']}, {c['start']})" for c in specs],
        "protocol": "within clip ground truth identities of the annotated clips; not an evaluation result",
        "chunk_seconds": args.chunk_seconds, "tracklets": len(labelled), "clips": stats,
        "before": {"thresholds": before_cal, "value": round(before[0], 4), "correct": round(before[1], 4), "wrong": round(before[2], 4)},
        "after": {"value": round(after[0], 4), "correct": round(after[1], 4), "wrong": round(after[2], 4)},
    })
    out = save(cal, ROOT / args.out)
    site_log.append("gt_calibration_done", "reid", {"site_id": settings.site, "path": str(args.out), "tau_accept": cal["tau_accept"],
                                                    "tau_reject": cal["tau_reject"], "face_weight_max": cal["face_weight_max"],
                                                    "before": cal["before"], "after": cal["after"], "tracklets": len(labelled)})
    ctx.store.engine.dispose()
    say(f"wrote {out}")
    print(json.dumps({k: v for k, v in cal.items() if k not in ("clips",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
