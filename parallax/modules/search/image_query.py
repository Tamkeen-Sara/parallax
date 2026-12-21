"""Module 3 search by example photo: find tracklets that look like a person in a photo.

An operator uploads a photo of a person, or picks a stored tracklet, and the system returns the
tracklets whose clothing and body appearance are nearest. The rules that make this safe to offer:

* Faces are hidden before anything is embedded. The embedded crop is the masked crop, so no face
  detail can reach the model (``parallax.core.privacy``: keypoints when known, otherwise the top
  of the person box, and a larger region when the photo is not a full body crop).
* The query is embedded with the same appearance embedder Module 2 used for the stored tracklets,
  so the query and the gallery share one space and the score is a cosine similarity.
* A reason and a time window are required, the number of calls per user per hour is limited, and
  every call is written to the hash-chained event log with who, why, when and which tracklets came
  back. The image bytes are never logged, only a short digest.
* Results are tracklets with their own Module 2 verdict copied unchanged. The search never names
  anyone and never says that two tracklets are the same person. A score is visual similarity only.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import defaultdict, deque
from typing import Any, Callable, Iterable, Optional, Sequence

import cv2
import numpy as np

from parallax.core.privacy import HEAD_SHARE, blur_heads

# A photo that is not a tall, full body crop usually shows a larger face, so more of it is hidden.
FULL_BODY_MIN_ASPECT = 1.6
PORTRAIT_HEAD_SHARE = 0.5
def score_meaning(masked: bool) -> str:
    """What the similarity score means, worded to match whether this search's photo had its face hidden."""
    basis = "the clothing and body appearance of your photo, with the face hidden," if masked else "your whole photo, face included,"
    return (
        f"The score is the cosine similarity between {basis} and each tracklet. A higher score means they "
        "look more alike. It is not a probability and it does not say that two tracklets are the same person."
    )


class ImageSearchError(Exception):
    """A refused search, with the HTTP status the API should answer with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class RateLimiter:
    """At most ``limit`` calls per key in any sliding ``window`` seconds."""

    def __init__(self, window: float = 3600.0):
        self.window = window
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, now: Optional[float] = None) -> bool:
        """Record a call and return True, or return False without recording when over the limit."""
        now = time.time() if now is None else now
        with self._lock:
            q = self._calls[key]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True


def decode_image(data: bytes, max_bytes: int) -> np.ndarray:
    if not data:
        raise ImageSearchError(400, "The photo is empty.")
    if len(data) > max_bytes:
        raise ImageSearchError(413, f"The photo is larger than {max_bytes // (1024 * 1024)} MB.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[0] < 16 or img.shape[1] < 8:
        raise ImageSearchError(400, "The file is not a usable image (JPEG or PNG, at least 16 by 8 pixels).")
    return img


def mask_query_crop(img: np.ndarray, keypoints: Optional[Sequence[Sequence[float]]] = None) -> np.ndarray:
    """A copy of one person crop with the head hidden, using pose keypoints when given.

    Without keypoints the top of the crop is hidden: ``HEAD_SHARE`` for a tall full body crop, and
    ``PORTRAIT_HEAD_SHARE`` for anything closer to square, where the face fills more of the frame.
    """
    h, w = img.shape[:2]
    if keypoints is not None:
        return blur_heads(img, [(0, 0, w, h)], [keypoints])
    share = HEAD_SHARE if h / max(1, w) >= FULL_BODY_MIN_ASPECT else PORTRAIT_HEAD_SHARE
    # head_box hides HEAD_SHARE of the box height, so the box is stretched to hide `share` instead.
    return blur_heads(img, [(0, 0, w, h * share / HEAD_SHARE)])


class ImageSearcher:
    """Runs searches by photo against the stored tracklets and writes the audit record."""

    def __init__(self, ctx: Any, embedder_fn: Callable[[], Any]):
        self.ctx = ctx
        self._embedder_fn = embedder_fn
        self.limiter = RateLimiter()
        self._live_fallback_embedder: Optional[Any] = None

    @property
    def cfg(self) -> Any:
        return self.ctx.settings.search

    def embedder(self) -> Any:
        e = self._embedder_fn()
        if e is not None and getattr(e, "can_embed_images", True):
            return e
        # A site that replays its live pipeline from a perception cache gives Module 2 a
        # CachedEmbedder, which can only replay vectors already in the cache. A fresh query photo
        # still needs embedding, so a live instance of the exact bundle version the cache was
        # built with is built once here and reused, keeping the query in the same vector space as
        # every stored tracklet (the embedder is still shared, just not the same object).
        live = self._live_fallback(e)
        if live is not None:
            return live
        raise ImageSearchError(503, "The appearance model cannot embed a new photo on this site (it replays cached vectors).")

    def _live_fallback(self, cached_embedder: Any) -> Optional[Any]:
        if self._live_fallback_embedder is not None:
            return self._live_fallback_embedder
        cache = getattr(cached_embedder, "cache", None)
        version = cache.meta.get("appearance") if cache is not None else None
        if not version:
            return None
        bdir = self.ctx.registry.resolve("reid", "appearance", version)
        if bdir is None:
            return None
        from parallax.modules.reid.embedders import build_embedder

        self._live_fallback_embedder = build_embedder("bundle", bdir)
        return self._live_fallback_embedder

    def validate(self, reason: Optional[str], ts_from: Optional[float], ts_to: Optional[float]) -> str:
        reason = (reason or "").strip()
        if len(reason) < self.cfg.image_min_reason_chars:
            raise ImageSearchError(422, f"Give a reason of at least {self.cfg.image_min_reason_chars} characters. It is written to the audit log.")
        if ts_from is None or ts_to is None:
            raise ImageSearchError(422, "A time window is required (from and to).")
        if ts_to <= ts_from:
            raise ImageSearchError(422, "The end of the time window must be after its start.")
        if ts_to - ts_from > self.cfg.image_max_window_hours * 3600:
            raise ImageSearchError(422, f"The time window may cover at most {self.cfg.image_max_window_hours:g} hours.")
        return reason

    def tracklet_crops(self, tracklet_id: str) -> list[np.ndarray]:
        doc = self.ctx.store.get("tracklet", tracklet_id)
        if not doc:
            raise ImageSearchError(404, "Unknown tracklet.")
        refs = list(doc.get("crop_refs") or []) or ([doc["thumb_ref"]] if doc.get("thumb_ref") else [])
        crops = []
        for ref in refs:
            try:
                img = cv2.imread(str(self.ctx.store.evidence_path(ref)))
            except ValueError:
                img = None
            if img is not None:
                crops.append(img)
        if not crops:
            raise ImageSearchError(404, "That tracklet has no stored crop to search with.")
        return crops

    def query_vector(self, crops: Iterable[np.ndarray], mask: bool = True) -> np.ndarray:
        """Mask every crop (unless told not to), embed them with Module 2's embedder and average them."""
        masked = [mask_query_crop(c) if mask else c for c in crops]
        vecs = np.asarray(self.embedder().embed(masked), np.float32)
        v = vecs.mean(0)
        return v / (np.linalg.norm(v) + 1e-8)

    def search(
        self,
        actor: str,
        crops: list[np.ndarray],
        reason: Optional[str],
        ts_from: Optional[float],
        ts_to: Optional[float],
        camera_ids: Optional[Sequence[str]] = None,
        k: Optional[int] = None,
        source: str = "upload",
        source_tracklet: Optional[str] = None,
        image_digest: Optional[str] = None,
        case_id: Optional[str] = None,
        mask: Optional[bool] = None,
    ) -> dict[str, Any]:
        reason = self.validate(reason, ts_from, ts_to)
        use_mask = self.cfg.mask_faces if mask is None else bool(mask)
        if not use_mask and not self.cfg.allow_unmasked:
            raise ImageSearchError(403, "This site masks faces in every search photo. An administrator can allow unmasked searches in the site file.")
        cams = sorted({c for c in (camera_ids or []) if c})
        k = max(1, min(int(k or self.cfg.image_max_results), self.cfg.image_max_results))
        log_base = {"source": source, "source_tracklet": source_tracklet, "reason": reason, "ts_from": ts_from, "ts_to": ts_to, "camera_ids": cams}
        if not self.limiter.check(actor, self.cfg.image_queries_per_hour):
            self.ctx.log.append("search_by_image_refused", actor, {**log_base, "why": "rate limit"}, case_id=case_id)
            raise ImageSearchError(429, f"Search by photo is limited to {self.cfg.image_queries_per_hour} calls per hour per user. Try again later.")
        store = self.ctx.store
        q = self.query_vector(crops, use_mask)
        window = {d["tracklet_id"]: d for d in store.query("tracklet", ts_from=ts_from, ts_to=ts_to, limit=100000)}
        rows: list[dict[str, Any]] = []
        for hit in store.search("reid_tracklet", q, k=max(1, store.count("tracklet")) + 1):
            d = window.get(hit["key"])
            if d is None or hit["key"] == source_tracklet or (cams and d["camera_id"] not in cams):
                continue
            rows.append(self._row(d, hit["score"]))
        rows.sort(key=lambda r: -r["score"])
        # One row per person: keep each person's best sighting, list the others, same as the text
        # search. Without this, the same identity's several tracklets in the window each scored
        # their own row, so one person could fill most of the results.
        grouped: dict[str, dict[str, Any]] = {}
        for r in rows:
            key = r["module2_id"] or r["tracklet_id"]
            if key not in grouped:
                grouped[key] = {**r, "other_sightings": []}
            else:
                grouped[key]["other_sightings"].append({"tracklet_id": r["tracklet_id"], "camera_id": r["camera_id"], "ts": r["ts"]})
        rows = list(grouped.values())[:k]
        self.ctx.log.append(
            "search_by_image",
            actor,
            {**log_base, "masked": use_mask, "embedder": self._embedder_fn().name, "image_digest": image_digest, "candidates": len(window), "results": [{"tracklet_id": r["tracklet_id"], "score": r["score"]} for r in rows]},
            case_id=case_id,
        )
        return {
            "results": rows,
            "searched_tracklets": len(window),
            "window": {"ts_from": ts_from, "ts_to": ts_to, "camera_ids": cams},
            "faces_masked": use_mask,
            "logged": True,
            "score_meaning": score_meaning(use_mask),
            "embedder": self._embedder_fn().name,
        }

    @staticmethod
    def _row(d: dict[str, Any], score: float) -> dict[str, Any]:
        # The Module 2 verdict is copied as it stands. Nothing here upgrades it to a claim of identity.
        return {
            "tracklet_id": d["tracklet_id"],
            "score": round(float(score), 4),
            "camera_id": d["camera_id"],
            "ts": d["start_ts"],
            "end_ts": d.get("end_ts"),
            "thumb_ref": d.get("thumb_ref"),
            "clip_url": f"/api/clip?tracklet_id={d['tracklet_id']}",
            "module2_verdict": d.get("verdict"),
            "module2_id": d.get("global_id"),
        }


def digest(data: bytes) -> str:
    """A short fingerprint for the audit log, so a repeated photo can be noticed without keeping it."""
    return hashlib.sha256(data).hexdigest()[:16]
