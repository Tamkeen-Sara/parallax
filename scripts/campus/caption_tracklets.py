"""Describe every stored tracklet of a site with the local vision model, for search.

Each tracklet's thumbnail goes to Qwen3-VL-2B on the lab machine (``agent.vlm_base_url``), which
returns one sentence on what the person wears, holds, carries and is doing, and the lists of things
held and carried. Search matches the things a query names against these descriptions
(``parallax.modules.search.captions``), so "a person holding a cat" finds the person with the cat
even though no attribute model has a word for a cat. Tracklets already described are skipped, so the
script can be run again, and ``--follow`` keeps describing new tracklets as the live run stores them.

    python scripts/campus/caption_tracklets.py --site configs/sites/campus_gpu.yaml --follow

The footage is never read: only the thumbnails the live pipeline already saved in the work area.
"""

from __future__ import annotations

import argparse
import time

import cv2

from parallax.core.context import Context
from parallax.modules.search.captions import VlmCaptioner, caption_pending


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", required=True)
    ap.add_argument("--workers", type=int, default=4, help="Requests sent to the model server at once; llama-server answers four by default")
    ap.add_argument("--follow", action="store_true", help="Keep describing new tracklets until nothing new arrives for --idle-rounds rounds")
    ap.add_argument("--every", type=float, default=120.0, help="Seconds between rounds with --follow")
    ap.add_argument("--idle-rounds", type=int, default=5)
    args = ap.parse_args()

    ctx = Context.load(args.site)
    s = ctx.settings
    if not s.agent.vlm_base_url:
        raise SystemExit("No vision model endpoint: set agent.vlm_base_url.")
    captioner = VlmCaptioner(s.agent.vlm_base_url, s.agent.vlm_model, s.data_class, tuple(s.agent.lab_hosts))

    def load_crop(d):
        ref = d.get("thumb_ref")
        return cv2.imread(str(ctx.store.evidence_path(ref))) if ref else None

    idle = 0
    while True:
        t0 = time.time()
        counts = caption_pending(ctx, captioner, load_crop, workers=args.workers, say=lambda m: print(f"site {s.site}: {m}", flush=True))
        print(f"site {s.site}: round done in {time.time() - t0:.0f} s: {counts}", flush=True)
        if not args.follow:
            break
        idle = idle + 1 if counts["captioned"] == 0 else 0
        if idle >= args.idle_rounds:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
