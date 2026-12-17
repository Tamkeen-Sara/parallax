"""Addendum item 2: a shortlist of candidate cross-day identity links for CR2, 17 against 18
September, built the same way as ``global_id_shortlist.py`` built one for D001 and D006, with the
same caution. It never decides a link; it only narrows which tracker ids are worth a person's
look, and every number it prints is explicitly not measured for accuracy, since no ground truth
exists for either recording.

Session A (17 September, 09:30 to 10:30) comes from the finished six-camera perception cache,
filtered to camera cr02. Session B (18 September, the single file whose start time a person read
by hand off its on-screen clock, see the worklog entry of 2026-12-17 07:35) comes from its own
perception cache, built once for this window only. Both caches share the same promoted appearance
bundle, so their tracklet vectors sit in one vector space.

    python scripts/gt/cr2_crossday_shortlist.py \
        --cache-a runs/perception_cache/campus_gpu/cache.pkl --camera-a cr02 \
        --cache-b runs/perception_cache/campus_cr02_18sep/cache.pkl \
        --out runs/gt/cr2_crossday_queue.csv --top-n 15
"""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "gt"))

from global_id_shortlist import cosine_matrix, global_top_n, percentile_rank  # noqa: E402

QUEUE_COLUMNS = ["session_a", "local_a", "session_b", "local_b", "candidate_global_id", "reason", "sections", "resolved"]


def track_embeddings(cache_path: Path, camera_id: Optional[str] = None, min_frames: int = 10) -> dict[str, np.ndarray]:
    """One averaged appearance vector per tracker id, from every frame's own stored embedding.

    A raw ByteTrack id that appears in only a handful of frames is usually a brief flicker, a
    partial occlusion or a false detection, not a person worth comparing across days: on the
    finished six-camera cache, about three tracker ids in four show up in under 5 frames. Those
    are dropped by ``min_frames`` before averaging, so the shortlist spends its top slots on
    tracks that were actually held for a while, not on single-frame noise.
    """
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)
    by_track: dict[str, list[np.ndarray]] = {}
    for session in cache["sessions"]:
        for fr in session:
            if camera_id is not None and fr["camera_id"] != camera_id:
                continue
            embs = fr.get("embs")
            if embs is None or len(embs) == 0:
                continue
            for pid, vec in zip(fr["persons"], embs):
                tid = str(pid["local_track_id"])
                by_track.setdefault(tid, []).append(np.asarray(vec, np.float32))
    return {tid: np.stack(vecs).mean(axis=0) for tid, vecs in by_track.items() if len(vecs) >= min_frames}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-a", type=Path, required=True)
    ap.add_argument("--camera-a", default=None, help="filter session A's cache to one camera id, when it holds more than one")
    ap.add_argument("--cache-b", type=Path, required=True)
    ap.add_argument("--camera-b", default=None)
    ap.add_argument("--label-a", default="cr02_17sep")
    ap.add_argument("--label-b", default="cr02_18sep")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/gt/cr2_crossday_queue.csv")
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--min-frames", type=int, default=10, help="drop a tracker id held for fewer frames than this before averaging")
    args = ap.parse_args(argv)

    emb_a = track_embeddings(args.cache_a, args.camera_a, min_frames=args.min_frames)
    emb_b = track_embeddings(args.cache_b, args.camera_b, min_frames=args.min_frames)
    print(f"{args.label_a}: {len(emb_a)} tracker ids; {args.label_b}: {len(emb_b)} tracker ids")

    ka, kb, sim = cosine_matrix(emb_a, emb_b)
    chosen = global_top_n(sim, args.top_n)
    note = ("not measured for accuracy: session B covers only the middle part of its class period, "
            "not the whole thing, and no ground truth exists for either recording, so this is a lead for a "
            "person to check by eye, never a reported identity count")
    rows = []
    for ia, ib in sorted(chosen, key=lambda p: -sim[p]):
        score = float(sim[ia, ib])
        pct = percentile_rank(sim, score)
        rows.append({
            "session_a": args.label_a, "local_a": ka[ia], "session_b": args.label_b, "local_b": kb[ib],
            "candidate_global_id": "",
            "reason": f"appearance similarity {score:.3f}, {pct:.1f}th percentile of every pair compared, "
                      f"one of the top {args.top_n} in the pair; a model shortlist, not a verified match; {note}",
            "sections": f"{args.label_a} vs {args.label_b}, same room (CR2), cross day", "resolved": "",
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    existed = args.out.exists() and args.out.stat().st_size > 0
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=QUEUE_COLUMNS)
        if not existed:
            w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} candidate cross-day links proposed, not measured for accuracy, written to {args.out}")
    print(f"generated {time.strftime('%Y-%m-%d %H:%M:%S')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
