"""Check a search/text_image bundle through the live runtime adapter on real person crops.

The script loads the bundle with ``OnnxTextImage`` (the same class ``SearchModule`` uses), embeds
the CHIRLA crops in ``data/chirla/reid_market_format`` and a fixed random sample of Market-1501
query images, ranks them for a few text queries, and writes one contact sheet per query (the top
crops, best first, with their cosine scores) plus ``summary.json`` to the output folder, so a
person can judge whether the ranking is plausible. Usage::

    python scripts/module3/runtime_check.py                      # latest staged search bundle
    python scripts/module3/runtime_check.py --bundle artifacts/search/text_image/<version>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import cv2
import numpy as np

from parallax.core.bundle import Registry
from parallax.modules.search.module import OnnxTextImage

REPO = Path(__file__).resolve().parents[2]
QUERIES = [
    "a man in a white shirt",
    "a man in a white shirt and black trousers",
    "a person wearing a red top",
    "a woman in a black dress",
    "a person in a blue jacket and jeans",
    "a man carrying a black backpack",
    "a person in a yellow shirt",
    "a person in green clothes",
]


def collect_crops(market_sample: int, seed: int) -> list[Path]:
    chirla = sorted((REPO / "data/chirla/reid_market_format").rglob("*.png")) + sorted((REPO / "data/chirla/reid_market_format").rglob("*.jpg"))
    market = sorted((REPO / "data/market1501/query").glob("*.jpg"))
    random.Random(seed).shuffle(market)
    # Some CHIRLA crops appear in both the query and the gallery folder; keep one copy of each.
    seen, unique = set(), []
    for p in chirla + market[:market_sample]:
        digest = hashlib.sha1(p.read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique.append(p)
    return unique


def contact_sheet(paths: list[Path], scores: list[float], title: str, h: int = 192, w: int = 96) -> np.ndarray:
    tiles = []
    for p, s in zip(paths, scores):
        img = cv2.resize(cv2.imread(str(p)), (w, h))
        cv2.putText(img, f"{s:.3f}", (2, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    row = np.concatenate(tiles, axis=1)
    header = np.full((28, row.shape[1], 3), 255, np.uint8)
    cv2.putText(header, title, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([header, row], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Rank real person crops with a search bundle")
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--artifacts", type=Path, default=REPO / "artifacts")
    ap.add_argument("--out", type=Path, default=REPO / "runs/module3/runtime_check")
    ap.add_argument("--market-sample", type=int, default=600)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query", action="append", default=None, help="a query to rank (repeatable); replaces the default list")
    args = ap.parse_args()

    bundle = args.bundle or Registry(args.artifacts).resolve("search", "text_image", "latest")
    if bundle is None:
        raise SystemExit("no search/text_image bundle found; import one or pass --bundle")
    model = OnnxTextImage(Path(bundle))
    paths = collect_crops(args.market_sample, args.seed)
    t0 = time.time()
    feats = model.embed_images([cv2.imread(str(p)) for p in paths])
    embed_s = time.time() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"bundle": model.name, "resize_mode": model.resize_mode, "crops": len(paths), "image_embed_seconds": round(embed_s, 1), "queries": {}}
    for q in args.query or QUERIES:
        scores = feats @ model.embed_text(q)
        top = np.argsort(-scores)[: args.top]
        slug = re.sub(r"[^a-z0-9]+", "_", q.lower()).strip("_")
        cv2.imwrite(str(args.out / f"{slug}.jpg"), contact_sheet([paths[i] for i in top], [float(scores[i]) for i in top], q))
        summary["queries"][q] = {
            "top": [{"crop": str(paths[i].relative_to(REPO)), "score": round(float(scores[i]), 4)} for i in top],
            "score_median_all": round(float(np.median(scores)), 4),
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "queries"}, indent=2))
    for q, v in summary["queries"].items():
        print(f"{q!r}: top {v['top'][0]['score']:.3f}, median {v['score_median_all']:.3f}")
    print("contact sheets in", args.out)


if __name__ == "__main__":
    main()
