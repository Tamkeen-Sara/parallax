"""Frozen V-JEPA 2 features on campus classrooms, per camera normality and the held-out room gap.

Runs on the lab GPU workstation and reads the footage drive directly: no copy of the footage is made
and nothing is uploaded. The footage is opened read only, the output folder must lie outside the
footage root (``FootageGuard``), and the footage tree is snapshotted (path, size, modification time)
before and after the run; any difference is reported and fails the run.

Steps, each resumable:

1. ``select``: from the ground truth inventory, sample clip start times inside the usable ranges of
   the training rooms (CR1 to CR4 by default) on the training weeks, plus the held-out room (CR5)
   and the test week of the training rooms for the gap measures. A clip is a reference
   ``(video_id, start_s)``; the file path stays inside this run and is never printed.
2. ``features``: a frozen V-JEPA 2 encoder embeds each clip (mean of its patch tokens). Only the
   vectors are written, to ``<out>/features.npz``; no frame or crop is kept.
3. ``score``: per camera normality from the training weeks (k nearest neighbour distance after
   standardising on that camera's training clips), checked on a held-out training day per camera;
   then the gaps:
   * held-out room: CR5 scored against the pooled model of the training rooms, against the
     in-domain held-out days (AUC 0.5 means no gap);
   * leave one room out: each training room scored by a model of the other three;
   * test week: each training room's own test week clips against its own model (time gap).

    python scripts/jepa/vjepa_campus.py all --footage F:/ --inventory runs/gt/inventory/files.csv \\
        --schedule runs/gt/schedule.csv --out D:/work/jepa_campus

The result, ``<out>/result.json``, holds counts, scores and AUCs only. Campus data never leaves the
lab machine; the V-JEPA 2 weights are downloaded from Hugging Face, which sends nothing from campus.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

log = logging.getLogger("parallax.jepa")
MODEL = "facebook/vjepa2-vitl-fpc64-256"


# Clip selection (pure, tested)


def parse_ranges(text: str) -> list[tuple[float, float]]:
    try:
        return [(float(a), float(b)) for a, b in json.loads(text or "[]")]
    except (ValueError, TypeError):
        return []


def train_dates(schedule_csv: Optional[Path], start: Optional[str], end: Optional[str]) -> tuple[str, str]:
    """The training weeks: given, or the date range of the schedule's train split."""
    if start and end:
        return start, end
    if schedule_csv is None or not schedule_csv.exists():
        raise SystemExit("give --train-from and --train-to, or a schedule with a train split")
    dates = sorted(r["date"] for r in csv.DictReader(schedule_csv.open(encoding="utf-8")) if r.get("split") == "train" and r.get("date"))
    if not dates:
        raise SystemExit("the schedule has no train split")
    return dates[0], dates[-1]


def select_clips(rows: list[dict[str, str]], rooms: list[str], heldout_room: str, train: tuple[str, str], per_file: int,
                 clip_s: float, seed: int) -> list[dict[str, Any]]:
    """Clip references with a role: train, train_holdout (one day per camera), test_week or heldout_room.

    Training rooms give train clips on the training weeks and test_week clips after them; the
    held-out room gives heldout_room clips on any date. The last training day of each camera is
    kept apart as train_holdout, so normality is checked on days its model never saw.
    """
    rng = random.Random(seed)
    usable = [r for r in rows if r.get("room") in set(rooms) | {heldout_room} and r.get("class", "clean") != "unusable"]
    last_day: dict[str, str] = {}
    for r in usable:
        if r["room"] in rooms and train[0] <= r["date"] <= train[1]:
            last_day[r["camera"]] = max(last_day.get(r["camera"], ""), r["date"])
    out = []
    for r in sorted(usable, key=lambda r: r["video_id"]):
        if r["room"] == heldout_room:
            role = "heldout_room"
        elif train[0] <= r["date"] <= train[1]:
            role = "train_holdout" if r["date"] == last_day.get(r["camera"]) else "train"
        elif r["date"] > train[1]:
            role = "test_week"
        else:
            continue
        spans = [(a, b - clip_s) for a, b in parse_ranges(r.get("usable_ranges", "")) if b - a > clip_s]
        if not spans:
            continue
        total = sum(b - a for a, b in spans)
        for _ in range(per_file):
            x = rng.uniform(0, total)
            for a, b in spans:
                if x <= b - a:
                    start = a + x
                    break
                x -= b - a
            out.append({"video_id": r["video_id"], "camera": r["camera"], "room": r["room"], "date": r["date"], "role": role,
                        "start_s": round(start, 2)})
    return out


# Normality and gaps (pure, tested)


def knn_scores(train: np.ndarray, test: np.ndarray, k: int = 10, exclude_self: bool = False) -> np.ndarray:
    """Mean distance to the k nearest training clips, after standardising each feature on the training clips.

    The distance is Euclidean divided by the square root of the dimension, so a clip one standard
    deviation away in every feature scores about 1 whatever the encoder width.
    """
    mu, sd = train.mean(0), train.std(0) + 1e-6
    a = (train - mu) / sd
    b = (test - mu) / sd
    sq = (b * b).sum(1)[:, None] + (a * a).sum(1)[None, :] - 2.0 * b @ a.T
    d = np.sqrt(np.maximum(sq, 0.0) / a.shape[1])
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    k = max(1, min(k, a.shape[0] - int(exclude_self)))
    return np.sort(d, axis=1)[:, :k].mean(1)


def auc(neg: np.ndarray, pos: np.ndarray) -> Optional[float]:
    """Probability that a gap clip scores above an in-domain clip; 0.5 means the two cannot be told apart."""
    if not len(neg) or not len(pos):
        return None
    allv = np.concatenate([neg, pos])
    ranks = allv.argsort().argsort().astype(float) + 1
    r_pos = ranks[len(neg):].sum()
    return round(float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 4)


def gap_report(feats: np.ndarray, meta: list[dict[str, Any]], rooms: list[str], heldout_room: str, k: int) -> dict[str, Any]:
    idx = defaultdict(list)
    for i, m in enumerate(meta):
        idx[(m["room"], m["camera"], m["role"])].append(i)
    sel = lambda rs, roles: np.array([i for i, m in enumerate(meta) if m["room"] in rs and m["role"] in roles], dtype=int)
    per_camera = {}
    holdout_scores_own = []
    for cam in sorted({m["camera"] for m in meta if m["room"] in rooms}):
        tr = np.array([i for i, m in enumerate(meta) if m["camera"] == cam and m["role"] == "train"], dtype=int)
        ho = np.array([i for i, m in enumerate(meta) if m["camera"] == cam and m["role"] == "train_holdout"], dtype=int)
        tw = np.array([i for i, m in enumerate(meta) if m["camera"] == cam and m["role"] == "test_week"], dtype=int)
        if len(tr) < k + 1:
            per_camera[cam] = {"train_clips": int(len(tr)), "status": f"insufficient: fewer than {k + 1} training clips"}
            continue
        s_tr = knn_scores(feats[tr], feats[tr], k, exclude_self=True)
        s_ho = knn_scores(feats[tr], feats[ho], k) if len(ho) else np.array([])
        s_tw = knn_scores(feats[tr], feats[tw], k) if len(tw) else np.array([])
        holdout_scores_own.extend(s_ho.tolist())
        per_camera[cam] = {"room": next(m["room"] for m in meta if m["camera"] == cam), "train_clips": int(len(tr)),
                           "holdout_day_clips": int(len(ho)), "test_week_clips": int(len(tw)),
                           "train_score_median": round(float(np.median(s_tr)), 4),
                           "holdout_day_score_median": round(float(np.median(s_ho)), 4) if len(s_ho) else None,
                           "test_week_score_median": round(float(np.median(s_tw)), 4) if len(s_tw) else None,
                           "test_week_auc_against_holdout_day": auc(s_ho, s_tw)}
    pooled_tr = sel(rooms, {"train"})
    pooled_ho = sel(rooms, {"train_holdout"})
    out: dict[str, Any] = {"per_camera": per_camera}
    if len(pooled_tr) > k:
        s_ho = knn_scores(feats[pooled_tr], feats[pooled_ho], k) if len(pooled_ho) else np.array([])
        cr5 = sel([heldout_room], {"heldout_room"})
        s_cr5 = knn_scores(feats[pooled_tr], feats[cr5], k) if len(cr5) else np.array([])
        out["heldout_room"] = {"room": heldout_room, "clips": int(len(cr5)), "in_domain_clips": int(len(pooled_ho)),
                               "in_domain_score_median": round(float(np.median(s_ho)), 4) if len(s_ho) else None,
                               "heldout_room_score_median": round(float(np.median(s_cr5)), 4) if len(s_cr5) else None,
                               "auc_against_in_domain": auc(s_ho, s_cr5)}
    loro = {}
    for room in rooms:
        others = [r for r in rooms if r != room]
        tr = sel(others, {"train"})
        ho_other = sel(others, {"train_holdout"})
        target = sel([room], {"train", "train_holdout"})
        if len(tr) <= k or not len(target):
            continue
        s_in = knn_scores(feats[tr], feats[ho_other], k) if len(ho_other) else np.array([])
        s_out = knn_scores(feats[tr], feats[target], k)
        loro[room] = {"clips": int(len(target)), "auc_against_in_domain": auc(s_in, s_out),
                      "score_median": round(float(np.median(s_out)), 4)}
    out["leave_one_room_out"] = loro
    return out


# Steps with I/O


def read_clip(path: Path, start_s: float, frames: int, stride: int) -> Optional[np.ndarray]:
    """``frames`` RGB frames from ``start_s``, every ``stride``-th frame, read only."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
        out = []
        i = 0
        while len(out) < frames:
            ok, img = cap.read()
            if not ok:
                return None
            if i % stride == 0:
                out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            i += 1
        return np.stack(out)
    finally:
        cap.release()


def step_features(args: argparse.Namespace, clips: list[dict[str, Any]], paths: dict[str, Path]) -> None:
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    out = args.out / "features.npz"
    done: dict[str, np.ndarray] = {}
    if out.exists():
        z = np.load(out, allow_pickle=False)
        done = {k: z["vecs"][i] for i, k in enumerate(z["keys"])}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit("no GPU found; this step is meant for the lab GPU (pass --allow-cpu for a small test)")
    proc = AutoVideoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    todo = [c for c in clips if f"{c['video_id']}@{c['start_s']}" not in done]
    log.info("features: %d clips to embed, %d already done, device %s", len(todo), len(done), device)
    t0 = time.time()
    for n, c in enumerate(todo, 1):
        key = f"{c['video_id']}@{c['start_s']}"
        video = read_clip(paths[c["video_id"]], c["start_s"], args.frames, args.stride)
        if video is None:
            log.warning("clip %s could not be read; skipped", key)
            continue
        inputs = proc(video, return_tensors="pt").to(device)
        with torch.inference_mode():
            tokens = model.get_vision_features(**{k: (v.half() if device == "cuda" and v.dtype == torch.float32 else v) for k, v in inputs.items()})
        done[key] = tokens.float().mean(1)[0].cpu().numpy()
        if n % 50 == 0 or n == len(todo):
            keys = sorted(done)
            np.savez(out, keys=np.array(keys), vecs=np.stack([done[k] for k in keys]))
            log.info("features %d of %d, %.2f s a clip", n, len(todo), (time.time() - t0) / n)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["select", "features", "score", "all"])
    ap.add_argument("--footage", type=Path, required=True, help="Footage root, read only")
    ap.add_argument("--inventory", type=Path, required=True, help="runs/gt/inventory/files.csv")
    ap.add_argument("--schedule", type=Path, default=None, help="runs/gt/schedule.csv, for the training weeks")
    ap.add_argument("--train-from", default=None)
    ap.add_argument("--train-to", default=None)
    ap.add_argument("--rooms", nargs="+", default=["CR1", "CR2", "CR3", "CR4"])
    ap.add_argument("--heldout-room", default="CR5")
    ap.add_argument("--per-file", type=int, default=6, help="Clips sampled per recording")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--stride", type=int, default=4, help="Keep every n-th frame")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from parallax.core.footage import FootageGuard, compare_snapshots, snapshot_tree

    guard = FootageGuard.for_roots([args.footage])
    guard.check_output(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    before = snapshot_tree(args.footage)
    rows = list(csv.DictReader(args.inventory.open(encoding="utf-8")))
    paths = {r["video_id"]: args.footage / r["rel_path"] for r in rows if r.get("rel_path")}
    sel_file = args.out / "clips.json"
    if args.step in ("select", "all") or not sel_file.exists():
        train = train_dates(args.schedule, args.train_from, args.train_to)
        clips = select_clips(rows, args.rooms, args.heldout_room, train, args.per_file, args.frames * args.stride / 25.0 + 1, args.seed)
        sel_file.write_text(json.dumps({"train_weeks": train, "clips": clips}, indent=1))
        counts: dict[str, int] = defaultdict(int)
        for c in clips:
            counts[c["role"]] += 1
        log.info("selected %d clips: %s (training weeks %s to %s)", len(clips), dict(counts), *train)
    clips = json.loads(sel_file.read_text())["clips"]
    if args.step in ("features", "all"):
        step_features(args, clips, paths)
    if args.step in ("score", "all"):
        z = np.load(args.out / "features.npz", allow_pickle=False)
        have = {k: i for i, k in enumerate(z["keys"])}
        meta = [c for c in clips if f"{c['video_id']}@{c['start_s']}" in have]
        feats = np.stack([z["vecs"][have[f"{c['video_id']}@{c['start_s']}"]] for c in meta]).astype(np.float32)
        report = gap_report(feats, meta, args.rooms, args.heldout_room, args.k)
        result = {"title": "V-JEPA 2 frozen features on campus classrooms: per camera normality and the held-out room gap",
                  "data_class": "campus", "model": args.model, "frames": args.frames, "stride": args.stride, "k": args.k,
                  "train_weeks": json.loads(sel_file.read_text())["train_weeks"], "rooms": args.rooms, "heldout_room": args.heldout_room,
                  "clips_scored": len(meta), **report,
                  "notes": ["Scores are mean standardised distances to the k nearest training clips of the model named; AUC 0.5 means no gap.",
                            "No label is used: this measures how far a room or a week is from the normality learned elsewhere, not anomaly detection accuracy."]}
        (args.out / "result.json").write_text(json.dumps(result, indent=1))
        log.info("held-out room AUC %s", (report.get("heldout_room") or {}).get("auc_against_in_domain"))
    after = snapshot_tree(args.footage)
    integrity = compare_snapshots(before, after)
    # Counts only: the names of footage files are never printed.
    log.info("footage integrity: %d files checked, %d added, %d removed, %d changed", integrity.files_checked,
             len(integrity.added), len(integrity.removed), len(integrity.changed))
    if not integrity.unchanged:
        log.error("the footage tree changed during the run; stop and find out which program wrote there")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
