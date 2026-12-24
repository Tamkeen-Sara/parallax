"""Replay Module 2 offline over the cached campus hour and count how people are split into ids.

The live wall runs Module 2 over the perception cache of site campus_gpu (four cameras, about
one hour). This script runs the same module over the same cached frames without the live server,
into a throwaway store in the work area, so a change to Module 2's matching can be measured on a
whole hour instead of on 30 second clips. Several variants can be run in one call; the cache is
loaded once. A variant is a JSON object of ``reid`` configuration overrides, with calibration
overrides under the key ``cal`` (for example ``{"cal": {"tau_accept": 0.82}}``).

For every variant it reports, per camera:

- the ids Module 2 gave out against the peak number of people in view at once;
- how new ids were created: unknown verdicts, the length of the tracklets that created them and
  the score of the best candidate they were compared with;
- ambiguous tracklets and why they were left without an id;
- a seat check for wrong merges: an id on a classroom camera whose tracklets sit far apart in the
  picture, which for seated students usually means two people under one id;
- on the annotated clip D001 (cr01, 09:30:06 to 09:30:36), which falls inside the cached hour,
  the ground truth persons are matched to the replayed tracklets by box overlap, and the share
  of labelled seconds with the right id, a split id (a second id for the same person) and a wrong
  merge (an id that also covers another person) is given separately.

Nothing here is an evaluation result: the D001 check covers 30 seconds of one camera.

    python scripts/campus/reid_hour_replay.py --variant "{}" --variant "{\\"cal\\": {\\"tau_accept\\": 0.82}}"
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CLASSROOMS = ("cr01", "cr03", "cr05")
D001 = {"item": "D001", "camera_id": "cr01", "start": "2026-09-17T09:30:06", "fps": 5.0}


def say(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_frames(cache_path: Path, cameras: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every cached frame of the given cameras, in playback order (by time).

    The cache is loaded through ``load_cache``, so Module 2's cached embedder reads the same copy.
    """
    from parallax.perception.cache import load_cache

    cache = load_cache(cache_path)
    frames = [f for s in cache.sessions for f in s if f["camera_id"] in cameras]
    frames.sort(key=lambda f: f["ts"])
    return frames, cache.meta


def d001_labels(frames: list[dict[str, Any]], tz) -> dict[int, dict[int, str]]:
    """Ground truth person ids of D001 for cached cr01 frames: {frame position: {person row: id}}."""
    from scipy.optimize import linear_sum_assignment

    from scripts.campus.gt_calibrate import iou_matrix, read_gt

    gt = read_gt(ROOT / "data/Annotated GT" / "D001.zip")
    start = datetime.fromisoformat(D001["start"]).replace(tzinfo=tz).timestamp()
    out: dict[int, dict[int, str]] = {}
    for k, f in enumerate(frames):
        if f["camera_id"] != D001["camera_id"] or not (start - 0.1 <= f["ts"] <= start + 30.1):
            continue
        i = int(round((f["ts"] - start) * D001["fps"]))
        boxes = gt.get(i, [])
        if not boxes or not f["persons"]:
            continue
        det = np.array([[p["bbox"][c] for c in ("x1", "y1", "x2", "y2")] for p in f["persons"]])
        m = iou_matrix(np.stack([b for _, b in boxes]), det)
        r, c = linear_sum_assignment(-m)
        out[k] = {int(j): f"D001:{boxes[i_][0]}" for i_, j in zip(r, c) if m[i_, j] >= 0.5}
    return out


def build_module(site: str, work: Path, variant: dict[str, Any]):
    """A Module 2 instance over a throwaway store, with the variant's overrides applied."""
    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.modules.reid.module import ReIDModule

    settings = load_settings(site)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    settings.store.url = f"sqlite:///{work.as_posix()}/p.db"
    settings.store.evidence_dir = str(work / "evidence")
    settings.store.eventlog_path = str(work / "log.jsonl")
    settings.allow_standins = sorted({*settings.allow_standins, "store:sqlite"})
    # Gait vectors are the same in every variant, so they are kept in a memo in the work area.
    settings.reid.gait_memo = str(work.parent / "gait_memo.npz")
    settings.reid.gait_memo_record = True
    cal_over = dict(variant.get("cal", {}))
    for k, v in variant.items():
        if k != "cal":
            setattr(settings.reid, k, v)
    if cal_over:
        # The site calibration with the variant's keys on top, written into the work area.
        cal = json.loads(Path(settings.reid.site_calibration).read_text()) if settings.reid.site_calibration else {}
        cal.update(cal_over)
        p = work / "calibration.json"
        p.write_text(json.dumps(cal))
        settings.reid.site_calibration = str(p)
    ctx = Context.from_settings(settings)
    # A throwaway store need not survive a crash, and a disk flush on every write made the replay
    # several times slower.
    from sqlalchemy import event

    event.listen(ctx.store.engine, "connect", lambda conn, _: conn.execute("PRAGMA synchronous=OFF"))
    ctx.store.engine.dispose()
    # Evidence pictures and live labels do not change any decision, and the replay has no pixels.
    ctx.store.save_image = lambda ref, image, quality=85: ref
    # Module 2 rewrites every identity document after every batch, for the web app; nothing in the
    # module reads them back during a run, and writing them was most of the replay's time.
    put = ctx.store.put
    ctx.store.put = lambda kind, *a, **k: None if kind in ("identity", "track_boxes", "gallery_state", "companion_edge") else put(kind, *a, **k)
    reid = ReIDModule()
    reid.load(ctx)
    reid._live_labels = lambda fc: None
    return reid, ctx


def run_variant(site: str, work: Path, variant: dict[str, Any], frames, gt_rows) -> dict[str, Any]:
    from parallax.core.schemas import Observation
    from parallax.modules.base import FrameContext

    reid, ctx = build_module(site, work, variant)
    cache = reid.embedder.cache
    verdicts: list[dict[str, Any]] = []
    reid.decision_listeners.append(lambda t, d: verdicts.append({**d, "camera_id": t.record.camera_id, "start": t.record.start_ts,
                                                                "end": t.record.end_ts, "n_frames": t.record.n_frames,
                                                                "gt": t.record.gt_identity, "box": np.median(np.array(t.boxes), 0).tolist(),
                                                                "face": t.face}))
    blank = np.zeros((1, 1, 3), np.uint8)
    peak: dict[str, list[int]] = collections.defaultdict(list)
    t0 = time.time()
    ts = 0.0
    for k, f in enumerate(frames):
        rows = gt_rows.get(k, {})
        persons = [Observation(**{**p, "gt_identity": rows.get(j)}) for j, p in enumerate(f["persons"])]
        objects: list = []
        cache.current_embs = f["embs"]
        cache.current_frame = f
        ts = f["ts"]
        peak[f["camera_id"]].append(len(persons))
        if k % 5000 == 0:
            say(f"  frame {k} of {len(frames)}, {len(reid.gallery.ids)} identities")
        reid.on_frame(FrameContext(f["camera_id"], int(f["frame_idx"]), ts, blank, persons, objects, channels=dict(f.get("channels") or {})))
    reid.flush(ts + 60.0)
    say(f"replayed {len(frames)} frames in {time.time() - t0:.0f} s")
    report = summarise(reid, verdicts, peak)
    if getattr(reid.gait, "memo", None) is not None:
        reid.gait.memo.save()
    ctx.store.engine.dispose()
    return report


def summarise(reid, verdicts: list[dict[str, Any]], peak: dict[str, list[int]]) -> dict[str, Any]:
    final = dict(reid.tracklet_gid)
    by_cam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for v in verdicts:
        v["final"] = final.get(v["tracklet_id"])
        by_cam[v["camera_id"]].append(v)
    cams: dict[str, Any] = {}
    for cam, vs in sorted(by_cam.items()):
        ids = {v["final"] for v in vs if v["final"]}
        unknown = [v for v in vs if v["verdict"] == "unknown"]
        amb = [v for v in vs if v["verdict"] == "ambiguous"]
        dur = np.array([v["end"] - v["start"] for v in unknown]) if unknown else np.zeros(1)
        best = np.array([v["candidates"][0][1] for v in unknown if v["candidates"]]) if unknown else np.zeros(1)
        counts = np.array(peak[cam])
        cams[cam] = {
            "ids": len(ids),
            "peak_in_view": int(counts.max()) if len(counts) else 0,
            "p95_in_view": float(np.percentile(counts, 95)) if len(counts) else 0,
            "tracklets": len(vs),
            "verdicts": dict(collections.Counter(v["verdict"] for v in vs)),
            "unknown_tracklet_seconds_p10_50_90": np.percentile(dur, [10, 50, 90]).round(1).tolist(),
            "unknown_under_10s": round(float(np.mean(dur < 10)), 3),
            "unknown_best_candidate_p10_50_90": np.percentile(best, [10, 50, 90]).round(3).tolist() if len(best) else None,
            "unknown_best_candidate_bins": {b: int(((best >= lo) & (best < hi)).sum()) for b, lo, hi in
                                            (("<0.7", -9, 0.7), ("0.7-0.8", 0.7, 0.8), ("0.8-tau_reject", 0.8, reid.gallery.tau_reject),
                                             ("tau_reject+", reid.gallery.tau_reject, 9))},
            "ambiguous_reasons": dict(collections.Counter(str(v.get("route")) + ": " + _reason(reid, v) for v in amb)),
            "seat_spread_ids": seat_spread(vs) if cam in CLASSROOMS else None,
        }
    return {
        "cross_camera": cross_camera(verdicts, reid),
        "face_audit": face_audit(verdicts),
        "identities": len(reid.gallery.ids),
        "stats": {k: v for k, v in reid.stats.items() if k != "embed_ms"},
        "cameras": cams,
        "d001": d001_score(verdicts),
        "thresholds": {"tau_accept": reid.gallery.tau_accept, "tau_reject": reid.gallery.tau_reject, "margin": reid.gallery.margin},
    }


def cross_camera(verdicts: list[dict[str, Any]], reid, window=("09:50", "10:10"), hop_floor_s: float = 60.0) -> dict[str, Any]:
    """Ids seen on more than one camera, links between a classroom and the corridor, and impossible hops.

    A hop is two time-consecutive sightings of one id on two different cameras. A classroom to
    classroom hop with a gap under ``hop_floor_s`` seconds (or overlapping in time) cannot be one
    person. Classroom and corridor links are written out (``links``) so a sample can be checked by eye.
    """
    from parallax.core.sitetime import local

    by_id: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for v in verdicts:
        if v["final"]:
            by_id[v["final"]].append(v)
    multi = both = both_window = impossible = 0
    links = []
    hop_counts: collections.Counter = collections.Counter()
    for gid, vs in by_id.items():
        cams = {v["camera_id"] for v in vs}
        if len(cams) > 1:
            multi += 1
        if cams & set(CLASSROOMS) and "ug01" in cams:
            both += 1
            hhmm = {local(v["start"]).strftime("%H:%M") for v in vs if v["camera_id"] == "ug01"}
            if any(window[0] <= h <= window[1] for h in hhmm):
                both_window += 1
        vs.sort(key=lambda v: v["start"])
        for a, b in zip(vs, vs[1:]):
            if a["camera_id"] == b["camera_id"]:
                continue
            gap = b["start"] - a["end"]
            hop_counts[f"{a['camera_id']}->{b['camera_id']}"] += 1
            if a["camera_id"] in CLASSROOMS and b["camera_id"] in CLASSROOMS and gap < hop_floor_s:
                impossible += 1
            if "ug01" in (a["camera_id"], b["camera_id"]):
                links.append({"id": gid, "from": [a["tracklet_id"], a["camera_id"], a["end"], a["box"]],
                              "to": [b["tracklet_id"], b["camera_id"], b["start"], b["box"]], "gap_s": round(gap, 1),
                              "score": b["score"], "route": b.get("route")})
    return {"ids_on_2plus_cameras": multi, "ids_on_classroom_and_ug01": both,
            f"ids_on_classroom_and_ug01_with_ug01_sighting_{window[0]}_{window[1]}": both_window,
            "impossible_classroom_hops_under_60s": impossible, "hops": dict(hop_counts), "links": links}


def face_audit(verdicts: list[dict[str, Any]], same: float = 0.7, differ: float = 0.15) -> dict[str, Any]:
    """An independent check of splits and wrong merges from faces, which take no part in the decisions.

    On the annotated clips, tracklet pairs of one person have a face cosine of at least 0.7 about
    half of the time and pairs of two people almost never (under 0.1 percent); pairs of two people
    fall below 0.15 about a third of the time and pairs of one person almost never. So, per camera:
    among tracklet pairs whose faces say "same person" (cosine at least ``same``), the share that
    Module 2 put under one id (higher means fewer splits), and among pairs whose faces say
    "different people" (below ``differ``), the share it put under one id (higher means more wrong
    merges). The pair set depends only on the tracklets, so variants are compared on the same pairs.
    """
    out: dict[str, Any] = {}
    by_cam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for v in verdicts:
        if v.get("face") is not None:
            by_cam[v["camera_id"]].append(v)
    for cam, vs in sorted(by_cam.items()):
        F = np.stack([v["face"] for v in vs]).astype(np.float32)
        sims = F @ F.T
        gids = np.array([v["final"] or f"none{i}" for i, v in enumerate(vs)])
        same_id = gids[:, None] == gids[None, :]
        iu = np.triu_indices(len(vs), 1)
        s, sid = sims[iu], same_id[iu]
        hi, lo = s >= same, s < differ
        out[cam] = {"tracklets_with_face": len(vs), "face_same_pairs": int(hi.sum()),
                    "face_same_pairs_same_id": round(float(sid[hi].mean()), 4) if hi.any() else None,
                    "face_differ_pairs": int(lo.sum()),
                    "face_differ_pairs_same_id": round(float(sid[lo].mean()), 5) if lo.any() else None}
    return out


def _reason(reid, v: dict[str, Any]) -> str:
    s = v["score"]
    if s < reid.gallery.tau_accept:
        return "between thresholds"
    return "contested or thin"


def seat_spread(vs: list[dict[str, Any]]) -> dict[str, Any]:
    """Ids whose tracklets on this camera sit far apart in the picture (more than one box height)."""
    per: dict[str, list[list[float]]] = collections.defaultdict(list)
    for v in vs:
        if v["final"]:
            per[v["final"]].append(v["box"])
    multi = 0
    spread_ids = 0
    for gid, boxes in per.items():
        if len(boxes) < 2:
            continue
        multi += 1
        b = np.array(boxes)
        c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
        h = float(np.median(b[:, 3] - b[:, 1]))
        d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1)).max()
        if d > h:
            spread_ids += 1
    return {"ids_with_2plus_tracklets": multi, "far_apart": spread_ids}


def d001_score(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Labelled seconds of D001 with the right id, a split id and a wrong merge."""
    lab = [v for v in verdicts if v["gt"]]
    if not lab:
        return {"labelled_tracklets": 0}
    dur = lambda v: max(v["end"] - v["start"], 0.5)
    overlap: dict[tuple[str, str], float] = collections.defaultdict(float)
    for v in lab:
        if v["final"]:
            overlap[(v["final"], v["gt"])] += dur(v)
    owner: dict[str, str] = {}
    used: set[str] = set()
    for (gid, gt), _ in sorted(overlap.items(), key=lambda kv: -kv[1]):
        if gid not in owner and gt not in used:
            owner[gid] = gt
            used.add(gt)
    # An id is a wrong merge for a person when it is owned by another person; it is a split when it
    # is owned by nobody (a second id for someone whose main id is another one).
    total = sum(dur(v) for v in lab)
    correct = split = merge = none = 0.0
    for v in lab:
        d = dur(v)
        if not v["final"]:
            none += d
        elif owner.get(v["final"]) == v["gt"]:
            correct += d
        elif v["final"] in owner:
            merge += d
        else:
            split += d
    gts = {v["gt"] for v in lab}
    ids_per_gt = {g: len({v["final"] for v in lab if v["gt"] == g and v["final"]}) for g in gts}
    gts_per_id = collections.Counter()
    for (gid, gt) in overlap:
        gts_per_id[gid] += 1
    return {
        "labelled_tracklets": len(lab), "persons": len(gts),
        "correct": round(correct / total, 4), "split": round(split / total, 4), "wrong_merge": round(merge / total, 4),
        "no_id": round(none / total, 4),
        "mean_ids_per_person": round(float(np.mean(list(ids_per_gt.values()))), 3),
        "ids_covering_2plus_persons": int(sum(1 for n in gts_per_id.values() if n > 1)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="configs/sites/campus_gpu.yaml")
    ap.add_argument("--cache", default="runs/perception_cache/campus_gpu/cache_face.pkl")
    ap.add_argument("--cameras", nargs="+", default=["cr01", "cr03", "cr05", "ug01"])
    ap.add_argument("--work", default="work/reid_hour")
    ap.add_argument("--variant", action="append", default=None, help="JSON overrides; repeat for several variants")
    ap.add_argument("--out", default=None, help="Write the reports as JSON here (inside the work area)")
    ap.add_argument("--minutes", type=float, default=0.0, help="Only the first N minutes (0 for all)")
    args = ap.parse_args()

    from parallax.core.config import load_settings
    from parallax.core.footage import FootageGuard  # noqa: F401  (the replay never reads footage)
    from parallax.core.sitetime import zone_of

    settings = load_settings(args.site)
    tz = zone_of(settings.timezone)
    say("loading the perception cache")
    frames, meta = load_frames(ROOT / args.cache, set(args.cameras))
    if args.minutes > 0:
        t_end = frames[0]["ts"] + args.minutes * 60
        frames = [f for f in frames if f["ts"] <= t_end]
    gt_rows = d001_labels(frames, tz)
    say(f"{len(frames)} frames of {sorted(args.cameras)}; D001 labelled on {len(gt_rows)} frames; sample rate {meta.get('sample_fps')}")
    variants = [json.loads(v) for v in (args.variant or ["{}"])]
    reports = []
    for i, v in enumerate(variants):
        say(f"variant {i}: {v}")
        rep = run_variant(args.site, ROOT / args.work / f"v{i}", copy.deepcopy(v), frames, gt_rows)
        rep = {"variant": v, "site_id": settings.site, **rep}
        reports.append(rep)
        shown = {**rep, "cross_camera": {k: x for k, x in rep["cross_camera"].items() if k != "links"}}
        print(json.dumps(shown, indent=1, default=str), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(reports, indent=1, default=str))


if __name__ == "__main__":
    main()
