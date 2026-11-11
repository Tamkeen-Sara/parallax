"""Build Event Records from what the platform already produces.

* ``clip_records_from_release``: one record per clip of a data pipeline release, from its
  reference clips and the stage 1 tracks the annotate stage wrote (MOT files). Used by the event
  label tasks of Module 1.
* ``tracklet_records_from_store`` and ``pair_records_from_store``: records for single tracklets
  and for pairs of tracklets from the live store, with Module 2's appearance vectors giving the
  pair similarity. Used by the attribute, description and identity pair tasks. When tracklets
  carry ground truth ids (CHIRLA and the synthetic demo), the gold labels come back too.

The data class of a release is ``public`` only when every admitted source is a public dataset;
anything else is treated as campus, so a mistake fails safe.
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.pipelines.annotation.event_record import build_record, pair_section, scene_summary, track_summary
from parallax.pipelines.data.annotate import read_mot


def release_data_class(release_dir: Path) -> str:
    stages = release_dir / "stages"
    ingest = json.loads((stages / "ingest.json").read_text())["result"]
    gate = json.loads((stages / "gate.json").read_text())["result"]
    admitted = set(gate["admitted"])
    videos = [v for v in ingest["videos"] if v.get("video_id") in admitted]
    return "public" if videos and all(v.get("consent") == "public_dataset" for v in videos) else "campus"


def clip_records_from_release(release_dir: str | Path, profiles: Optional[dict[str, dict[str, Any]]] = None,
                              dataset: Optional[str] = None) -> list[dict[str, Any]]:
    d = Path(release_dir)
    stages = d / "stages"
    segment = json.loads((stages / "segment.json").read_text())["result"]
    annotate = json.loads((stages / "annotate.json").read_text())["result"]
    data_class = release_data_class(d)
    out = []
    for clip in segment["clips"]:
        files = annotate["clips"].get(clip["clip_id"])
        if not files:
            continue
        fps = float(clip["fps"])
        by_track: dict[int, list[tuple[float, float, float, float, float]]] = {}
        for r in read_mot(d / files["mot"]):
            by_track.setdefault(r.track_id, []).append(((r.frame - 1) / fps, r.x, r.y, r.x + r.w, r.y + r.h))
        tracks = [track_summary(f"{clip['camera_id']}:{tid}:{clip['start_frame']}", clip["camera_id"], rows, fps)
                  for tid, rows in sorted(by_track.items()) if len(rows) >= 2]
        ref = {"clip_id": clip["clip_id"], "video_id": clip["video_id"], "start_frame": clip["start_frame"],
               "end_frame": clip["end_frame"], "start_s": clip.get("start_s"), "end_s": clip.get("end_s")}
        out.append(build_record("clip", [ref], scene_summary(clip["camera_id"], clip["site"], clip.get("start_time"),
                                                            (profiles or {}).get(clip["camera_id"])),
                                tracks, data_class, dataset or d.name, built_by={"tracks": annotate["settings"]}))
    return out


def _track_from_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """A track summary from a stored tracklet, which keeps timing and attributes but not every box."""
    return {"tracklet_id": doc["tracklet_id"], "camera_id": doc["camera_id"], "start_s": 0.0,
            "end_s": round(doc["end_ts"] - doc["start_ts"], 3), "duration_s": round(doc["end_ts"] - doc["start_ts"], 3),
            "n_boxes": int(doc.get("n_frames", 0)), "mean_box_h": doc.get("attributes", {}).get("mean_box_h"),
            "median_speed_px_s": None, "path_len_px": None, "displacement_px": None,
            "attributes": {k: v for k, v in (doc.get("attributes") or {}).items() if not k.startswith("gt_")},
            "pose": None, "walking_frames": doc.get("walking_frames"), "visibility": doc.get("visibility")}


def _ref(doc: dict[str, Any]) -> dict[str, Any]:
    return {"tracklet_id": doc["tracklet_id"], "start_s": 0.0, "end_s": round(doc["end_ts"] - doc["start_ts"], 3)}


def tracklet_records_from_store(ctx: Any, data_class: Optional[str] = None, limit: int = 100_000) -> list[dict[str, Any]]:
    dc = data_class or ctx.settings.data_class
    out = []
    for doc in ctx.store.query("tracklet", limit=limit, newest_first=False):
        scene = scene_summary(doc["camera_id"], ctx.settings.site, None)
        out.append(build_record("tracklet", [_ref(doc)], scene, [_track_from_doc(doc)], dc, ctx.settings.site))
    return out


def thumb_images(ctx: Any) -> Any:
    """An image provider for model steps: the stored crop of each tracklet a record refers to."""
    import cv2

    def provider(record: dict[str, Any]) -> list[Any]:
        out = []
        for ref in record["unit"]["refs"]:
            doc = ctx.store.get("tracklet", ref.get("tracklet_id", ""))
            if doc and doc.get("thumb_ref"):
                img = cv2.imread(str(ctx.store.evidence_path(doc["thumb_ref"])))
                if img is not None:
                    out.append(img)
        return out

    return provider


def pair_records_from_store(ctx: Any, max_pairs: int = 500, seed: int = 0, cross_camera_only: Optional[bool] = None,
                            positive_share: float = 0.5, data_class: Optional[str] = None) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Pairs of stored tracklets with their appearance similarity, and gold labels where known.

    Pairs with ground truth are sampled so that about ``positive_share`` are the same person,
    because random pairs are almost all different people and would make the task trivial.
    """
    dc = data_class or ctx.settings.data_class
    docs = [d for d in ctx.store.query("tracklet", limit=1_000_000, newest_first=False)]
    if cross_camera_only is None:
        # With one camera there are no cross camera pairs, so same camera pairs are built instead.
        cross_camera_only = len({d["camera_id"] for d in docs}) > 1
    vec = {d["tracklet_id"]: ctx.store.get_vector("reid_tracklet", d["tracklet_id"]) for d in docs}
    docs = [d for d in docs if vec.get(d["tracklet_id"]) is not None]
    rng = random.Random(seed)
    pairs = [(a, b) for a, b in itertools.combinations(docs, 2)
             if not cross_camera_only or a["camera_id"] != b["camera_id"]]
    # Consecutive chunks of one tracker id are the pairs most worth a person's look: the tracker may have
    # jumped from one seated person to the next between them, and the chunk logic trusts it. They go first.
    by_track: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for d in docs:
        by_track.setdefault((d["camera_id"], d.get("local_track_id", -1)), []).append(d)
    continuations = []
    for chunks in by_track.values():
        chunks.sort(key=lambda d: d["start_ts"])
        continuations += list(zip(chunks, chunks[1:]))
    rng.shuffle(continuations)
    continuations = continuations[: max(1, max_pairs // 2)]
    cont_keys = {(a["tracklet_id"], b["tracklet_id"]) for a, b in continuations}
    pos = [p for p in pairs if p[0].get("gt_identity") and p[0].get("gt_identity") == p[1].get("gt_identity")]
    neg = [p for p in pairs if p[0].get("gt_identity") and p[1].get("gt_identity") and p[0]["gt_identity"] != p[1]["gt_identity"]]
    rest = [p for p in pairs if not (p[0].get("gt_identity") and p[1].get("gt_identity"))]
    rng.shuffle(pos), rng.shuffle(neg), rng.shuffle(rest)
    n_pos = min(len(pos), int(max_pairs * positive_share))
    chosen = pos[:n_pos] + neg[:max_pairs - n_pos]
    chosen += rest[:max(0, max_pairs - len(chosen))]
    chosen = continuations + [p for p in chosen if (p[0]["tracklet_id"], p[1]["tracklet_id"]) not in cont_keys][: max(0, max_pairs - len(continuations))]
    records, gold = [], {}
    for a, b in chosen:
        if a["start_ts"] > b["start_ts"]:
            a, b = b, a
        ta, tb = _track_from_doc(a), _track_from_doc(b)
        va, vb = vec[a["tracklet_id"]], vec[b["tracklet_id"]]
        sim = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))
        pair = pair_section(ta, tb, sim, a["start_ts"], b["start_ts"])
        scene = scene_summary(a["camera_id"], ctx.settings.site, None)
        rec = build_record("tracklet_pair", [_ref(a), _ref(b)], scene, [ta, tb], dc, ctx.settings.site, pair=pair,
                           built_by={"similarity": "reid_tracklet appearance vectors"})
        records.append(rec)
        if a.get("gt_identity") and b.get("gt_identity"):
            gold[rec["record_id"]] = "same" if a["gt_identity"] == b["gt_identity"] else "different"
    return records, gold
