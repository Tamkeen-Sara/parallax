"""The attire analysis (Task 2.12): how Module 2 performs on people in concealing garments, on a schedule.

The rule from the label schema holds here. ``concealing`` is an evaluation stratum derived from the
annotators' ``coverage_level`` label. Code that decides anything (matching, routing, alerting,
search) never reads it. That is why this file lives with the evaluation code, why the tag is kept in
its own ``attire_tag`` document per tracklet and not on the tracklet, and why the runtime only calls
the neutral ``AttireAnalysis.tick``. ``tests/test_attire_analysis.py`` scans the decision folders for
the word and for these document kinds.

Two sources fill a tag:

- ``annotator``: a human ``coverage_level`` label. This is gold.
- ``proposal``: a value proposed by the local vision model for an unlabelled tracklet. It is marked as
  a proposal and counts in the analysis only at or above ``analysis.proposal_min_confidence``.

A tracklet with neither is ``unknown``, and the report states how many there are.

Limit that every report repeats: no public dataset has full face and body concealment, so the
strata are small on public data, and the controlled stress test (``mask_face_and_hair``) covers
only open attire images with the face and hair region masked, which is a simulation, not a measurement
of real concealing garments.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import Any, Optional

import numpy as np

from parallax.core.labels import concealing_attire as _stratum_of_coverage

STRATA = ("concealing", "open", "unknown")
LIMIT_NOTE = (
    "No public dataset has full face and body concealment. Strata are small on public data, a model "
    "proposed tag is less reliable than an annotator's label, and the stress test only masks the face and "
    "hair of open attire images, so it simulates concealment without measuring real garments."
)
TAG_KIND = "attire_tag"
REPORT_KIND = "analysis_report"


# Tags.

def set_tag(ctx: Any, tracklet_id: str, coverage_level: Optional[str], source: str, confidence: float = 1.0, producer: Optional[str] = None, ts: Optional[float] = None) -> dict[str, Any]:
    """Store the tag of one tracklet. ``source`` is ``annotator`` or ``proposal``; ``None`` coverage means unknown."""
    if source not in ("annotator", "proposal"):
        raise ValueError("source must be 'annotator' or 'proposal'")
    existing = ctx.store.get(TAG_KIND, tracklet_id)
    if existing and existing.get("source") == "annotator" and source == "proposal":
        return existing  # a human label is never replaced by a model proposal
    doc = {
        "tracklet_id": tracklet_id,
        "concealing": None if coverage_level is None else _stratum_of_coverage(coverage_level),
        "coverage_level": coverage_level,
        "source": source,
        "confidence": float(confidence),
        "producer": producer or ("annotator" if source == "annotator" else "vision-model"),
        "ts": ts if ts is not None else time.time(),
    }
    ctx.store.put(TAG_KIND, tracklet_id, doc, ts=doc["ts"], status=source)
    return doc


def ingest_attribute_labels(ctx: Any, records: list[dict[str, Any]]) -> int:
    """Turn human-reviewed label records of type ``attributes`` that carry a ``coverage_level`` into annotator tags.

    Only for records a person decided (``produced_by.kind == "human"``); a model's own proposal goes
    through ``ingest_attribute_proposals`` instead, so it is never mistaken for a gold label.
    """
    n = 0
    for rec in records:
        tid = (rec.get("source") or {}).get("tracklet_id")
        level = (rec.get("attributes") or {}).get("coverage_level")
        if rec.get("type") == "attributes" and tid and level and (rec.get("produced_by") or {}).get("kind") == "human":
            set_tag(ctx, tid, level, "annotator", producer="human")
            n += 1
    return n


def ingest_attribute_proposals(ctx: Any, records: list[dict[str, Any]]) -> int:
    """Turn the local vision model's own ``coverage_level`` proposals into proposal tags.

    ``records`` are the engine's label records for an auto-annotation run (never a human review), so
    every one becomes a tag with source ``proposal``, its confidence read off the matching stored
    ``proposal`` document (the label record itself carries no confidence).
    """
    from parallax.pipelines.annotation.engine import item_id

    n = 0
    for rec in records:
        tid = (rec.get("source") or {}).get("tracklet_id")
        level = (rec.get("attributes") or {}).get("coverage_level")
        if rec.get("type") != "attributes" or not tid or not level:
            continue
        task, record_id = rec.get("task"), rec.get("event_record_id")
        p = ctx.store.get("proposal", f"p-{item_id(task, record_id)}") if task and record_id else None
        conf = float(p["confidence"]) if p else 0.5
        set_tag(ctx, tid, level, "proposal", confidence=conf, producer=(rec.get("produced_by") or {}).get("name") or "vision-model")
        n += 1
    return n


def stratum_of(tag: Optional[dict[str, Any]], min_confidence: float) -> str:
    """The stratum a tag puts a tracklet in: annotator labels and confident proposals count, the rest is unknown."""
    if not tag or tag.get("concealing") is None:
        return "unknown"
    if tag.get("source") == "proposal" and float(tag.get("confidence", 0.0)) < min_confidence:
        return "unknown"
    return "concealing" if tag["concealing"] else "open"


# Statistics.

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """A proportion with its Wilson interval; NaN when there is nothing to count."""
    if n <= 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, centre - half), min(1.0, centre + half)


def diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = 1.96) -> Optional[dict[str, float]]:
    """Difference of two proportions with the Newcombe interval; None when either side is empty."""
    if n1 <= 0 or n2 <= 0:
        return None
    p1, l1, u1 = wilson(k1, n1, z)
    p2, l2, u2 = wilson(k2, n2, z)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return {"diff": d, "low": lo, "high": hi, "significant": bool(lo > 0 or hi < 0)}


def _prop(k: int, n: int) -> dict[str, Any]:
    p, lo, hi = wilson(k, n)
    return {"value": None if n == 0 else p, "low": None if n == 0 else lo, "high": None if n == 0 else hi, "k": k, "n": n}


def _mean_ci(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"value": None, "low": None, "high": None, "n": 0}
    a = np.asarray(values, dtype=float)
    m = float(a.mean())
    half = 1.96 * float(a.std(ddof=1)) / math.sqrt(len(a)) if len(a) > 1 else 0.0
    return {"value": m, "low": m - half, "high": m + half, "n": len(a)}


def _identity(row: dict[str, Any]) -> dict[str, Any]:
    return (row.get("attributes") or {}).get("identity") or {}


def gid_to_person(rows: list[dict[str, Any]], gold: dict[str, str]) -> dict[str, str]:
    """Which gold person each global id stands for, by majority over the gold tracklets that carry it."""
    votes: dict[str, Counter] = {}
    for r in rows:
        g = gold.get(r["tracklet_id"])
        if g and r.get("global_id"):
            votes.setdefault(r["global_id"], Counter())[g] += 1
    return {gid: c.most_common(1)[0][0] for gid, c in votes.items()}


def channel_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """How much each evidence channel contributed: how often it produced a score and how high the scores were.

    ``usable`` is availability times the mean score, a rough measure of how much evidence the channel
    gave in this stratum. The weakest channel is the one with the smallest ``usable``. It is a pointer for
    the repair work of Task 2.10, not a causal claim.
    """
    out: dict[str, Any] = {}
    for name in ("appearance", "gait"):
        scores = [(_identity(r).get("channels") or {}).get(name) for r in rows]
        have = [s for s in scores if s is not None]
        avail = len(have) / len(rows) if rows else 0.0
        mean = float(np.mean(have)) if have else 0.0
        out[name] = {"availability": avail, "mean_score": mean if have else None, "usable": avail * max(0.0, mean)}
    routes = Counter((_identity(r).get("channels") or {}).get("route", "none") for r in rows)
    out["routes"] = dict(routes)
    cands = {k: v for k, v in out.items() if k in ("appearance", "gait")}
    out["weakest"] = min(cands, key=lambda k: cands[k]["usable"]) if rows else None
    return out


def stratum_stats(rows: list[dict[str, Any]], gold: dict[str, str], who: dict[str, str], hours: float) -> dict[str, Any]:
    n = len(rows)
    idv = [_identity(r) for r in rows]
    abstained = sum(1 for i in idv if (i.get("channels") or {}).get("route") == "abstain")
    ambiguous = sum(1 for r in rows if r.get("verdict") == "ambiguous")
    known = sum(1 for r in rows if r.get("verdict") == "known")
    unknown = sum(1 for r in rows if r.get("verdict") == "unknown")
    has_gold = [r for r in rows if r["tracklet_id"] in gold]
    known_gold = [r for r in has_gold if r.get("verdict") == "known"]
    right = sum(1 for r in known_gold if who.get(r.get("global_id")) == gold[r["tracklet_id"]])
    return {
        "tracklets": n,
        "abstention_rate": _prop(abstained, n),
        "ambiguous_rate": _prop(ambiguous, n),
        "known_share": _prop(known, n),
        "unknown_share": _prop(unknown, n),
        "mean_reliability": _mean_ci([float(i["reliability"]) for i in idv if "reliability" in i]),
        "new_provisional_ids_per_hour": (unknown / hours) if hours > 0 else None,
        "gold_tracklets": len(has_gold),
        "accuracy": _prop(right, len(has_gold)),
        "wrong_id_rate": _prop(len(known_gold) - right, len(known_gold)),
        "channels": channel_summary(rows),
    }


def build_report(ctx: Any, ts_from: float, ts_to: float, min_confidence: float = 0.8) -> dict[str, Any]:
    """Compute the per stratum numbers for tracklets that started in the window, and for all tracklets so far."""
    all_rows = ctx.store.query("tracklet", ts_to=ts_to, limit=1_000_000, newest_first=False)
    tags = {t["tracklet_id"]: t for t in ctx.store.query(TAG_KIND, limit=1_000_000)}
    gold: dict[str, str] = {r["tracklet_id"]: str(r["gt_identity"]) for r in all_rows if r.get("gt_identity")}
    for g in ctx.store.query("identity_gold", limit=1_000_000):
        gold[g["tracklet_id"]] = str(g["identity"])
    who = gid_to_person(all_rows, gold)

    def split(rows: list[dict[str, Any]], hours: float) -> dict[str, Any]:
        by: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATA}
        for r in rows:
            by[stratum_of(tags.get(r["tracklet_id"]), min_confidence)].append(r)
        stats = {s: stratum_stats(by[s], gold, who, hours) for s in STRATA}
        labelled = len(by["concealing"]) + len(by["open"])
        comp = {}
        for metric in ("abstention_rate", "ambiguous_rate", "wrong_id_rate"):
            a, b = stats["concealing"][metric], stats["open"][metric]
            comp[metric] = diff_ci(a["k"], a["n"], b["k"], b["n"])
        return {
            "strata": stats,
            "unknown_tag_share": (len(by["unknown"]) / len(rows)) if rows else None,
            "labelled_tracklets": labelled,
            "concealing_minus_open": comp,
            "weakest_channel": {s: stats[s]["channels"]["weakest"] for s in STRATA if stats[s]["tracklets"]},
        }

    window_rows = [r for r in all_rows if ts_from <= float(r["start_ts"]) <= ts_to]
    hours = max(1e-9, (ts_to - ts_from) / 3600.0)
    span_h = max(1e-9, (ts_to - min((float(r["start_ts"]) for r in all_rows), default=ts_from)) / 3600.0)
    return {
        "window": {"from": ts_from, "to": ts_to, "hours": hours, "tracklets": len(window_rows)},
        "in_window": split(window_rows, hours),
        "cumulative": split(all_rows, span_h),
        "limit_note": LIMIT_NOTE,
    }


class AttireAnalysis:
    """The periodic job. ``tick`` is given site time (the frame timestamp), so it behaves the same in a replay.

    The first call fixes the start of the first window. Each time the site clock has moved
    ``analysis.interval_minutes`` past the end of the last window, one report is built, stored as an
    ``analysis_report`` document and logged. ``force`` closes the current window at once, which the
    runtime does at the end of a recording.
    """

    def __init__(self, ctx: Any):
        self.ctx = ctx
        cfg = ctx.settings.analysis
        self.interval_s = float(cfg.interval_minutes) * 60.0
        self.min_confidence = float(cfg.proposal_min_confidence)
        self.window_start: Optional[float] = None
        self.reports = 0

    def tick(self, site_ts: float, force: bool = False) -> Optional[dict[str, Any]]:
        if self.interval_s <= 0:
            return None
        if self.window_start is None:
            self.window_start = site_ts
            if not force:
                return None
        if not force and site_ts - self.window_start < self.interval_s:
            return None
        if force and site_ts <= self.window_start:
            return None
        return self.report(self.window_start, site_ts)

    def report(self, ts_from: float, ts_to: float) -> dict[str, Any]:
        body = build_report(self.ctx, ts_from, ts_to, self.min_confidence)
        self.reports += 1
        rid = f"attire-{int(ts_to)}"
        doc = {"report_id": rid, "kind": "attire", "ts": ts_to, "interval_minutes": self.interval_s / 60.0, **body}
        self.ctx.store.put(REPORT_KIND, rid, doc, ts=ts_to, status="attire")
        sizes = {s: body["in_window"]["strata"][s]["tracklets"] for s in STRATA}
        self.ctx.log.append("analysis_report", "analysis", {"report_id": rid, "window": body["window"], "tracklets_by_stratum": sizes, "unknown_tag_share": body["in_window"]["unknown_tag_share"]})
        self.window_start = ts_to
        return doc


# Controlled stress test.

def mask_face_and_hair(image: np.ndarray, head_fraction: float = 0.22) -> np.ndarray:
    """A copy of a person crop with the head region (face and hair) covered in black.

    On a standing full body crop the head is about the top fifth. Covering it simulates a face covering and
    a head covering. Hair, ears and the neck line carry identity cues, so the test shows how much of
    each channel's evidence sat there.
    """
    out = image.copy()
    rows = max(1, int(round(out.shape[0] * head_fraction)))
    out[:rows] = 0
    return out


def stress_test(images: list[tuple[str, np.ndarray]], embedder: Any, head_fraction: float = 0.22) -> dict[str, Any]:
    """How much the appearance channel degrades when face and hair are masked, on open attire images.

    ``images`` are ``(person_id, bgr_crop)`` pairs, at least two per person. Each person's first image is
    the gallery entry (kept intact) and the others are probes, scored twice: intact and masked. Reports
    the mean cosine between a probe's intact and masked embedding, and rank-1 before and after.
    The gait channel uses keypoints from video, which still images do not have, so it is reported as not
    measured instead of guessed.
    """
    by: dict[str, list[np.ndarray]] = {}
    for pid, img in images:
        by.setdefault(pid, []).append(img)
    people = [p for p, v in by.items() if len(v) >= 2]
    if len(people) < 2:
        raise ValueError("the stress test needs at least two people with two images each")
    gallery = np.asarray(embedder.embed([by[p][0] for p in people]), dtype=np.float32)
    probes = [(p, img) for p in people for img in by[p][1:]]
    clean = np.asarray(embedder.embed([i for _, i in probes]), dtype=np.float32)
    masked = np.asarray(embedder.embed([mask_face_and_hair(i, head_fraction) for _, i in probes]), dtype=np.float32)

    def norm(x: np.ndarray) -> np.ndarray:
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    gallery, clean, masked = norm(gallery), norm(clean), norm(masked)
    truth = np.asarray([people.index(p) for p, _ in probes])
    r1_clean = float((np.argmax(clean @ gallery.T, axis=1) == truth).mean())
    r1_masked = float((np.argmax(masked @ gallery.T, axis=1) == truth).mean())
    own_clean = (clean @ gallery.T)[np.arange(len(probes)), truth]
    own_masked = (masked @ gallery.T)[np.arange(len(probes)), truth]
    return {
        "people": len(people),
        "probes": len(probes),
        "head_fraction": head_fraction,
        "channels": {
            "appearance": {
                "measured": True,
                "self_similarity_intact_vs_masked": float(np.mean(np.sum(clean * masked, axis=1))),
                "true_match_score_intact": float(own_clean.mean()),
                "true_match_score_masked": float(own_masked.mean()),
                "rank1_intact": r1_clean,
                "rank1_masked": r1_masked,
                "rank1_drop": r1_clean - r1_masked,
            },
            "gait": {"measured": False, "reason": "still images carry no keypoint sequence, so the gait channel cannot be tested here"},
        },
        "embedder": getattr(embedder, "name", "unknown"),
        "limit_note": LIMIT_NOTE,
    }
