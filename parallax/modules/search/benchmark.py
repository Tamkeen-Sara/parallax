"""Benchmark ranking for Module 3: text-to-person search over a fixed gallery of person images.

The ``search-rstpreid`` suite calls ``rank_gallery(ctx, query, k, bundle_dir)`` once per caption.
The gallery is a JSONL file of ``{"id", "path"}`` lines (written by
``scripts/module3/prepare_rstpreid_test.py``), with image paths relative to that file. Gallery
embeddings are computed once per bundle and gallery and kept in memory, so ranking 2,000 queries
costs 2,000 text embeddings and one pass over the images.

The ranking uses the same ``OnnxTextImage`` adapter and preprocessing as the live search, so the
suite measures the bundle exactly as the platform would run it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from parallax.modules.search.module import OnnxTextImage

DEFAULT_GALLERY = "data/rstpreid/test_gallery.jsonl"
REPO_ROOT = Path(__file__).resolve().parents[3]

_CACHE: dict[tuple[str, str], tuple[OnnxTextImage, list[str], np.ndarray]] = {}


def _resolve(p: str) -> Path:
    path = Path(p).expanduser()
    if path.is_absolute():
        return path
    for base in (Path.cwd(), REPO_ROOT):
        if (base / path).exists():
            return base / path
    return Path.cwd() / path


def load_gallery(bundle_dir: Path, gallery: Path, batch_size: int = 64) -> tuple[OnnxTextImage, list[str], np.ndarray]:
    """Load the bundle and embed every gallery image, reusing an earlier result for the same pair."""
    key = (str(Path(bundle_dir).resolve()), str(gallery.resolve()))
    if key not in _CACHE:
        model = OnnxTextImage(Path(bundle_dir))
        rows = [json.loads(line) for line in gallery.read_text(encoding="utf-8").splitlines() if line.strip()]
        ids, feats = [], []
        for i in range(0, len(rows), batch_size):
            chunk = rows[i: i + batch_size]
            crops = []
            for r in chunk:
                img = cv2.imread(str(gallery.parent / r["path"]))
                if img is None:
                    raise FileNotFoundError(f"gallery image not readable: {gallery.parent / r['path']}")
                crops.append(img)
            feats.append(model.embed_images(crops))
            ids.extend(str(r["id"]) for r in chunk)
        _CACHE[key] = (model, ids, np.concatenate(feats))
    return _CACHE[key]


def rank_gallery(ctx: Any, query: str, k: int, bundle_dir: Optional[Path] = None, gallery: Optional[str] = None) -> list[dict[str, Any]]:
    """Return the ``k`` gallery images most similar to ``query``, best first, with cosine scores.

    ``bundle_dir`` is the candidate bundle the gate is testing; without it the production
    ``search/text_image`` bundle is used. The gallery file comes from ``gallery``, then the
    ``PARALLAX_SEARCH_GALLERY`` environment variable, then ``data/rstpreid/test_gallery.jsonl``.
    """
    from parallax.pipelines.evaluation.runner import SkipSuite

    if bundle_dir is None and ctx is not None:
        bundle_dir = ctx.bundle_dir("search", "text_image")
    if bundle_dir is None:
        raise SkipSuite("no search/text_image bundle to evaluate; import one with: parallax bundle import bundle_search_text_image.zip")
    path = _resolve(gallery or os.environ.get("PARALLAX_SEARCH_GALLERY") or DEFAULT_GALLERY)
    if not path.exists():
        raise SkipSuite(f"gallery file not found: {path}. Build it with scripts/module3/prepare_rstpreid_test.py")
    model, ids, feats = load_gallery(Path(bundle_dir), path)
    scores = feats @ model.embed_text(query)
    top = np.argsort(-scores)[:k]
    return [{"tracklet_id": ids[i], "score": float(scores[i])} for i in top]
