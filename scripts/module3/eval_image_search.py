"""Measure Module 3 search by photo on stored tracklets that have ground truth identities.

Each tracklet with a ``gt_identity`` is used once as the query photo (its stored crops). The task is
to find the same person on a different camera. Same camera sightings of the query person are
ignored, as in the usual cross camera protocol. The script reads a COPY of a run store and its
evidence folder, never the original, and measures the real ``ImageSearcher`` path, so the masking,
the embedder and the ranking are the ones an operator gets.

Two gallery settings are reported:
  labelled   only tracklets that have a ground truth identity are candidates.
  all        every tracklet is a candidate. Unlabelled tracklets count as wrong, so this is a lower
             bound: some of them may show the same person.

Usage:
  python scripts/module3/eval_image_search.py --db copy/parallax.db --evidence copy/evidence \
      --bundle artifacts/reid/appearance/<version> [--reembed-gallery] --out result.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from parallax.core.config import Settings  # noqa: E402
from parallax.core.context import Context  # noqa: E402
from parallax.modules.reid.embedders import OnnxAppearanceEmbedder  # noqa: E402
from parallax.modules.search import image_query  # noqa: E402


def average_precision(relevant: list[bool]) -> float:
    hits, total = 0, 0.0
    for i, r in enumerate(relevant, 1):
        if r:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def evaluate(searcher, docs, ranked_ids_for, scope: str) -> dict:
    labelled = {d["tracklet_id"] for d in docs if d.get("gt_identity")}
    rank1, rank5, aps, chance = [], [], [], []
    for q in docs:
        if not q.get("gt_identity"):
            continue
        ranking = ranked_ids_for(q)
        by_id = {d["tracklet_id"]: d for d in docs}
        rel_ids = {d["tracklet_id"] for d in docs if d.get("gt_identity") == q["gt_identity"] and d["camera_id"] != q["camera_id"]}
        if not rel_ids:
            continue
        junk = {d["tracklet_id"] for d in docs if d.get("gt_identity") == q["gt_identity"] and d["camera_id"] == q["camera_id"]}
        ranking = [t for t in ranking if t not in junk and t != q["tracklet_id"] and (scope == "all" or t in labelled)]
        flags = [t in rel_ids for t in ranking]
        rank1.append(float(flags[0]))
        rank5.append(float(any(flags[:5])))
        aps.append(average_precision(flags))
        chance.append(len(rel_ids) / max(1, len(ranking)))
        del by_id
    return {"queries": len(aps), "rank1": round(float(np.mean(rank1)), 4), "rank5": round(float(np.mean(rank5)), 4),
            "mAP": round(float(np.mean(aps)), 4), "chance_rank1": round(float(np.mean(chance)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--bundle", required=True, help="reid/appearance bundle folder (read only)")
    ap.add_argument("--reembed-gallery", action="store_true", help="replace the stored gallery vectors with this bundle's, from the stored crops")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix="m3eval_"))
    s = Settings()
    s.store.url = f"sqlite:///{Path(args.db).as_posix()}"
    s.store.evidence_dir = str(Path(args.evidence))
    s.store.eventlog_path = str(work / "log.jsonl")
    s.store.artifacts_dir = str(work / "art")
    s.search.image_queries_per_hour = 10**9
    s.search.image_max_results = 10**6
    s.search.image_max_window_hours = 10**6
    ctx = Context.from_settings(s)
    emb = OnnxAppearanceEmbedder(args.bundle)
    searcher = image_query.ImageSearcher(ctx, lambda: emb)
    docs = ctx.store.query("tracklet", limit=100000, newest_first=False)
    if args.reembed_gallery:
        for d in docs:
            crops = searcher.tracklet_crops(d["tracklet_id"])
            v = emb.embed(crops).mean(0)
            ctx.store.add_vector("reid_tracklet", d["tracklet_id"], v / (np.linalg.norm(v) + 1e-8), owner=d.get("global_id"), camera_id=d["camera_id"], ts=d["start_ts"])
    t0 = min(d["start_ts"] for d in docs) - 1
    t1 = max(d["start_ts"] for d in docs) + 1
    reason = "Offline evaluation on public CHIRLA tracklets"
    out = {"bundle": emb.name, "gallery": "re-embedded with this bundle" if args.reembed_gallery else "stored vectors of the run",
           "tracklets": len(docs), "labelled_tracklets": sum(1 for d in docs if d.get("gt_identity")),
           "identities": len({d["gt_identity"] for d in docs if d.get("gt_identity")}), "runs": {}}
    real_mask = image_query.mask_query_crop
    for name, fn in (("masked", real_mask), ("unmasked", lambda img, keypoints=None: img.copy())):
        image_query.mask_query_crop = fn
        cache: dict[str, list[str]] = {}

        def ranked(q):
            if q["tracklet_id"] not in cache:
                res = searcher.search("eval", searcher.tracklet_crops(q["tracklet_id"]), reason, t0, t1, None, 10**6, "tracklet", q["tracklet_id"])
                cache[q["tracklet_id"]] = [r["tracklet_id"] for r in res["results"]]
            return cache[q["tracklet_id"]]

        out["runs"][name] = {scope: evaluate(searcher, docs, ranked, scope) for scope in ("labelled", "all")}
    image_query.mask_query_crop = real_mask
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
