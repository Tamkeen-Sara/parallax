"""Re-embed a perception cache with a different appearance bundle, keeping detections, tracks and poses.

The public CHIRLA cache was built with a CLIP-ReID bundle that had seen CHIRLA identities in training,
so its identity numbers are not trustworthy. This script reads every frame of the recordings again,
cuts out each cached person box, embeds it with the clean bundle and writes a new cache. Detection,
tracking and pose are not run again, so it is far cheaper than a rebuild. Run it on Kaggle with the
public CHIRLA videos (public data only), then point ``perception.cache`` of the public site at the
new file.

    python scripts/module2/reembed_cache.py --site configs/sites/chirla.yaml \
        --cache runs/perception_cache/chirla/campus_cache.pkl \
        --bundle <registry>/reid/appearance/<clean version> --out runs/perception_cache/chirla/clean_cache.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.core.config import load_settings


def reembed_cache(settings, cache_path: str | Path, out_path: str | Path, embedder: Any, version: Optional[str] = None, log_every: int = 500) -> Path:
    """Write ``out_path``: the cache with every frame's embeddings recomputed by ``embedder``."""
    from parallax.modules.reid.module import crop
    from parallax.perception.cache import PerceptionCache, sessions_of
    from parallax.perception.video import Feed, merged_feeds

    cache = PerceptionCache(cache_path)
    t0, n, missing = time.time(), 0, 0
    for cams in sessions_of(settings):
        feeds = [Feed(c, settings.perception.sample_fps) for c in cams]
        for fr in merged_feeds(feeds):
            f = cache.get(fr.camera_id, fr.recorded_ts)
            if f is None:
                missing += 1
                continue
            boxes = [p["bbox"] for p in f["persons"]]
            crops = [crop(fr.image, b if isinstance(b, (list, tuple)) else [b["x1"], b["y1"], b["x2"], b["y2"]]) for b in boxes]
            f["embs"] = np.asarray(embedder.embed(crops), np.float16) if crops else np.zeros((0, 1), np.float16)
            n += 1
            if log_every and n % log_every == 0:
                print(f"  {n} frames, {time.time() - t0:.0f} s", flush=True)
        for fe in feeds:
            fe.close()
    if n == 0:
        raise SystemExit("no frame of the recordings matched the cache; check the site file against the cache's site")
    meta = dict(cache.meta, embedder=embedder.name, appearance=version, reembedded_from=str(cache_path), reembedded_frames=n,
                reembed_seconds=round(time.time() - t0, 1), frames_not_in_cache=missing)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump({"meta": meta, "sessions": cache.sessions}, fh)
    print(json.dumps({k: meta[k] for k in ("embedder", "appearance", "reembedded_frames", "frames_not_in_cache")}))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, help="Site file listing the recordings the cache was built from")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bundle", required=True, help="Folder of the clean reid/appearance bundle")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true", help="Run the embedder on the CPU only")
    args = ap.parse_args()
    from parallax.modules.reid.embedders import build_embedder

    settings = load_settings(args.site)
    if settings.data_class != "public":
        raise SystemExit("refusing: this script is meant for public data (data_class: public); campus caches are rebuilt on the lab workstation")
    bundle = Path(args.bundle)
    if args.cpu:
        from parallax.modules.reid.embedders import OnnxAppearanceEmbedder

        embedder = OnnxAppearanceEmbedder(bundle, ["CPUExecutionProvider"])
    else:
        embedder = build_embedder("bundle", bundle)
    reembed_cache(settings, args.cache, args.out, embedder, version=bundle.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
