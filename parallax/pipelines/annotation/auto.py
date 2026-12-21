"""Automatic annotation: from video to every label in ``docs/LABELS.md``, with no person in the loop.

One run reads video, runs the shared perception and Module 2 on sampled frames, builds Event
Records, lets the proposers and judges of the annotation engine read them, and writes one JSON
Lines file per label type. The stages are:

1. perception: person boxes, tracks, poses and objects (the detector the site file names);
2. tracklets and Module 2: purity checked tracklets, pseudonymous ids such as P17, a verdict
   (known, unknown, ambiguous) and the reliability of each evidence channel;
3. cascade: Tier 1 and Tier 2 anomaly events;
4. Event Records: one per clip chunk and one per tracklet, from which every label is derived;
5. proposers and judges of the engine (identity pairs, anomaly clips and, when a lab vision
   language model is configured, attributes and descriptions), then routing and the review queue.

Rules that this module enforces in code:

* Machine labels and labels from a person are written to different folders. A person's label is
  ``human_final``; nothing in this module can produce one except by reading a stored review.
* An anomaly label is always ``proposed``, whatever produced it.
* Labels carry the id of the Event Record they came from and say who or what produced them.
* A step that could not run (a model or a GPU is missing, or no vision language model server is
  configured) is listed in the manifest as skipped with the reason, never silently left out.
* Campus data never goes to a model host outside the lab network (``check_egress``), and nothing
  is written inside a footage folder (``FootageGuard``).
* Ground truth identities that some public sources ship are never copied into a label.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2

from parallax import __version__
from parallax.core.config import Settings, load_settings
from parallax.core.context import Context
from parallax.core.footage import FootageGuard
from parallax.core.labels import (
    LABEL_TYPES,
    NORMAL,
    SCHEMA_VERSION,
    label_severity,
    validate_label_file,
)
from parallax.core.schemas import Camera
from parallax.core.sitetime import local
from parallax.orchestrator.llm import check_egress
from parallax.pipelines.annotation.backends import OpenAICompatBackend
from parallax.pipelines.annotation.engine import final_label_of, label_record, run_task
from parallax.pipelines.annotation.event_record import (
    build_record,
    scene_summary,
    track_summary,
)
from parallax.pipelines.annotation.queue import QueueError, build_queue
from parallax.pipelines.annotation.spec import LabelTaskSpec, load_spec
from parallax.pipelines.annotation.study import items_of
from parallax.pipelines.data.common import canonical_json, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path("configs/annotation/tasks")
MACHINE_STATUSES = ("auto", "proposed")
OBJECT_CLASS_MAP = {"backpack": "backpack", "handbag": "bag", "bag": "bag", "suitcase": "suitcase"}
EVENT_KIND_TO_CLASS = {"fall": "fall", "abandoned_object": "abandoned_object"}
VLM_TASKS = ("attribute_coverage_level", "attribute_outer_layer", "search_description")
ACTOR_AUTO = "annotate_auto"


class AutoError(RuntimeError):
    """The run cannot start or cannot finish. The message says what to change."""


@dataclass
class AutoOptions:
    site: str
    out: Path
    start_s: float = 0.0
    end_s: Optional[float] = None
    max_videos: Optional[int] = None
    max_frames: Optional[int] = None
    chunk_s: float = 60.0
    max_pairs: int = 300
    queue_size: int = 200
    seed: int = 0
    sample_fps: Optional[float] = None
    index: Optional[Path] = None
    footage_root: Optional[Path] = None
    clips: Optional[Path] = None
    vlm_base_url: Optional[str] = None
    vlm_model: Optional[str] = None
    vlm_tasks: Optional[tuple[str, ...]] = None  # limit the vision tasks to these; None runs all of VLM_TASKS
    tasks_dir: Optional[Path] = None


@dataclass
class _Source:
    """One video as it was fed: which camera, where it starts on the corrected clock, its frame rate."""

    camera_id: str
    video_id: str
    start_ts: float
    fps: float
    width: int = 0
    height: int = 0
    window: tuple[float, Optional[float]] = (0.0, None)


class _Stages:
    """Runs and logs the stages. Each stage and each skip is an entry in the hash-chained event log."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.rows: list[dict[str, Any]] = []
        self.skipped: list[dict[str, str]] = []

    @contextmanager
    def run(self, name: str) -> Iterator[dict[str, Any]]:
        info: dict[str, Any] = {}
        self.ctx.log.append("annotate_auto.stage_start", ACTOR_AUTO, {"stage": name})
        t0 = time.perf_counter()
        try:
            yield info
        finally:
            row = {"stage": name, "status": "ran", "seconds": round(time.perf_counter() - t0, 2), **info}
            self.rows.append(row)
            self.ctx.log.append("annotate_auto.stage_end", ACTOR_AUTO, row)

    def skip(self, name: str, reason: str) -> None:
        self.skipped.append({"item": name, "reason": reason})
        self.ctx.log.append("annotate_auto.skipped", ACTOR_AUTO, {"item": name, "reason": reason})


def _spec(opts: AutoOptions, task: str) -> LabelTaskSpec:
    for base in (opts.tasks_dir, TASK_DIR, REPO_ROOT / TASK_DIR):
        if base is not None and (Path(base) / f"{task}.yaml").exists():
            return load_spec(Path(base) / f"{task}.yaml")
    raise AutoError(f"no task spec {task}.yaml in {opts.tasks_dir or TASK_DIR}")


def cameras_from_index(index_dir: Path, root: Path, site: str, clips: Optional[Path]) -> tuple[list[Camera], dict[str, tuple[float, Optional[float]]], list[dict[str, str]]]:
    """Cameras for the videos of a footage index, read only. Unreadable and unresolved videos are reported.

    The index stores each video's start time and its clock offset; the feed adds the offset, so the
    start time is passed on unchanged. A clip list (JSON Lines of ``video_id``, ``start_s``, ``end_s``)
    limits the run to those videos and windows.
    """
    wanted: dict[str, tuple[float, Optional[float]]] = {}
    if clips:
        for line in Path(clips).read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                wanted[str(c["video_id"])] = (float(c.get("start_s", 0.0)), c.get("end_s"))
    cams: list[Camera] = []
    skipped: list[dict[str, str]] = []
    with (index_dir / "footage_index.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vid = row["video_id"]
            if wanted and vid not in wanted:
                continue
            if row.get("status") != "ok" or row.get("time_status") == "unresolved" or not row.get("start_time"):
                skipped.append({"item": f"video {vid}", "reason": f"index status {row.get('status')}, time {row.get('time_status')}: {row.get('error', '')}".strip()})
                continue
            cams.append(Camera(camera_id=row["camera_code"], name=row["camera_code"], site=site, source=str(root / row["rel_path"]),
                               start_time=dt.datetime.fromisoformat(row["start_time"]), clock_offset_s=float(row.get("clock_offset_s") or 0.0)))
    return cams, wanted, skipped


def check_models_allowed(settings: Settings, vlm_base_url: Optional[str]) -> None:
    """Refuse a model host outside the lab network when the site holds campus data."""
    if vlm_base_url:
        check_egress("openai_compatible", vlm_base_url, settings.data_class, tuple(settings.agent.lab_hosts))


def _prepare(opts: AutoOptions) -> tuple[Context, dict[str, tuple[float, Optional[float]]], list[dict[str, str]]]:
    settings = load_settings(opts.site)
    check_models_allowed(settings, opts.vlm_base_url)
    roots = [opts.footage_root] if opts.footage_root else []
    out = FootageGuard.for_roots(roots).check_output(opts.out)
    for cam in settings.cameras:
        if "://" not in cam.source and FootageGuard.for_roots([Path(cam.source).parent]).root_containing(out):
            raise AutoError(f"the output folder {out} is inside the folder of {cam.source}; choose another folder")
    windows: dict[str, tuple[float, Optional[float]]] = {}
    skipped: list[dict[str, str]] = []
    if opts.index:
        if not opts.footage_root:
            raise AutoError("--index needs --footage-root, the folder the index was built from")
        settings.cameras, windows, skipped = cameras_from_index(opts.index, opts.footage_root, settings.site, opts.clips)
    if opts.max_videos:
        settings.cameras = settings.cameras[: opts.max_videos]
    if not settings.cameras:
        raise AutoError("no videos to annotate: the site file lists no cameras, or the index and clip list matched none")
    if opts.sample_fps:
        settings.perception.sample_fps = opts.sample_fps
    work = out / "work"
    shutil.rmtree(work, ignore_errors=True)
    for stale in (out / "labels", out / "event_records.jsonl", out / "withheld.jsonl", out / "manifest.json"):
        shutil.rmtree(stale, ignore_errors=True) if stale.is_dir() else stale.unlink(missing_ok=True)
    settings.store.url = f"sqlite:///{(work / 'parallax.db').as_posix()}"
    settings.store.evidence_dir = str(work / "evidence")
    settings.store.eventlog_path = str(work / "eventlog.jsonl")
    out.mkdir(parents=True, exist_ok=True)
    return Context.from_settings(settings), windows, skipped


def _make_feed(cam: Camera, fps: float, window: tuple[float, Optional[float]]):
    """A feed that starts and stops inside the requested window of the video."""
    from parallax.perception.video import Feed

    class WindowedFeed(Feed):
        def read(self):  # type: ignore[override]
            fr = super().read()
            if fr is not None and window[1] is not None and fr.frame_idx / self.fps > float(window[1]):
                self.done = True
                return None
            return fr

    f = WindowedFeed(cam, fps)
    if window[0] > 0 and not f.is_stream:
        n = int(window[0] * f.fps)
        f.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        f.frame_idx = n - 1
    return f


def _clip_box(b: list[float], w: int, h: int) -> Optional[list[float]]:
    x1, y1, x2, y2 = max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3])
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)] if x2 - x1 >= 2 and y2 - y1 >= 2 else None


class _Capture:
    """Everything shared perception saw, kept so that frame level labels can be written afterwards."""

    def __init__(self) -> None:
        self.persons: list[dict[str, Any]] = []
        self.objects: list[dict[str, Any]] = []
        self.sources: list[_Source] = []
        self.invalid_boxes = 0
        self.frames = 0
        self.tracklet_data: dict[str, Any] = {}
        self.purity_cuts: dict[str, list[int]] = {}

    def source_for(self, camera_id: str, ts: float) -> Optional[_Source]:
        cands = [s for s in self.sources if s.camera_id == camera_id and s.start_ts <= ts + 1e-6]
        return max(cands, key=lambda s: s.start_ts) if cands else None


def run_perception(ctx: Context, opts: AutoOptions, windows: dict[str, tuple[float, Optional[float]]], st: _Stages,
                   skipped_videos: list[dict[str, str]]) -> tuple[_Capture, Any, Any, Any]:
    """Frames in, perception, Module 2 and the cascade. Returns the capture and the three modules."""
    from parallax.core.strict import check_models
    from parallax.modules.anomaly.module import AnomalyModule
    from parallax.modules.base import FrameContext
    from parallax.modules.reid.module import ReIDModule
    from parallax.modules.search.module import SearchModule
    from parallax.perception.pipeline import Perception
    from parallax.perception.video import merged_feeds

    s = ctx.settings
    # Stops here when a stand-in model would run on a real site without the site file naming it.
    for standin in check_models(s, ctx):
        ctx.log.append("standin_in_use", "annotation_engine", standin.to_dict())
    if s.perception.cache:
        from parallax.perception.cache import CachedPerception, load_cache

        perception: Any = CachedPerception(load_cache(s.perception.cache))
    else:
        perception = Perception(s.perception)
    reid, anomaly, search = ReIDModule(), AnomalyModule(), SearchModule()
    for m in (reid, anomaly, search):
        m.load(ctx)
    cap = _Capture()
    from parallax.live.activity import ActivityLog

    activity = ActivityLog(ctx, s.activity.window_seconds)
    reid.listeners += [search.on_tracklet_closed, activity.on_tracklet, lambda t: cap.tracklet_data.__setitem__(t.record.tracklet_id, t)]
    anomaly.tracklet_resolver = reid.tracklet_for

    # A purity cut is the moment the tracker's id passes from one person to another. The builder
    # reports the closed segment; a new segment without a predecessor means the cut was a purity cut
    # (a long-stay chunk always remembers the chunk before it).
    original_update = reid.builder.update

    def update_and_note(obs, crops, embs, faces=None):
        closed = original_update(obs, crops, embs, faces)
        for seg in closed:
            nxt = reid.builder.active.get((seg.camera_id, seg.local_track_id))
            if nxt is not None and nxt.prev_tracklet is None:
                cap.purity_cuts.setdefault(seg.tracklet_id, []).append(nxt.start_frame)
        return closed

    reid.builder.update = update_and_note  # type: ignore[method-assign]
    st.rows.append({"stage": "models_loaded", "status": "ran", "detector": getattr(getattr(perception, "detector", None), "name", "cache"),
                    "pose": getattr(getattr(perception, "pose", None), "name", "cache"), "embedder": reid.embedder.name, "gait": reid.gait.name,
                    "fall_specialist": anomaly.fall.name})

    groups: dict[str, list[tuple[Any, Camera]]] = {}
    for cam in s.cameras:
        vid = Path(cam.source).stem
        try:
            f = _make_feed(cam, s.perception.sample_fps, windows.get(vid, (opts.start_s, opts.end_s)) if windows else (opts.start_s, opts.end_s))
        except RuntimeError as e:
            skipped_videos.append({"item": f"video {vid}", "reason": str(e)})
            ctx.log.append("feed_dropped", ACTOR_AUTO, {"camera_id": cam.camera_id, "reason": str(e)})
            continue
        day = local(f.start_ts).strftime("%Y-%m-%d")
        groups.setdefault(day, []).append((f, cam))
        cap.sources.append(_Source(cam.camera_id, vid, f.start_ts, f.fps, window=windows.get(vid, (opts.start_s, opts.end_s))))
    last_ts = 0.0
    with st.run("perception_tracklets_cascade") as info:
        stop = False
        for day in sorted(groups):
            feeds = [f for f, _ in groups[day]]
            for fr in merged_feeds(feeds):
                if opts.max_frames and cap.frames >= opts.max_frames:
                    stop = True
                    break
                cap.frames += 1
                last_ts = fr.ts
                src = cap.source_for(fr.camera_id, fr.ts)
                h, w = fr.image.shape[:2]
                if src and not src.width:
                    src.width, src.height = w, h
                res = perception(fr)
                fc = FrameContext(fr.camera_id, fr.frame_idx, fr.ts, fr.image, res.persons, res.objects)
                for o in res.persons:
                    box = _clip_box(o.bbox.as_list(), w, h)
                    if box is None:
                        cap.invalid_boxes += 1
                        continue
                    cap.persons.append({"camera_id": o.camera_id, "local": o.local_track_id, "frame": fr.frame_idx, "ts": fr.ts,
                                        "video_id": src.video_id if src else "", "bbox": box, "score": round(o.score, 3),
                                        "kps": [[round(v, 2) for v in k] for k in o.keypoints] if o.keypoints else None})
                for ob in res.objects:
                    box = _clip_box(ob.bbox.as_list(), w, h)
                    if box is not None:
                        cap.objects.append({"camera_id": ob.camera_id, "local": ob.local_track_id, "frame": fr.frame_idx, "ts": fr.ts,
                                            "video_id": src.video_id if src else "", "bbox": box, "label": ob.label, "score": round(ob.score, 3)})
                reid.on_frame(fc)
                activity.observe_camera(fr.camera_id, fr.ts)
                activity.tick(fr.ts)
                anomaly.on_frame(fc)
                anomaly.due_second_looks(fr.ts)
            for f in feeds:
                f.close()
            reid.flush(last_ts + 1)
            activity.tick(last_ts + s.activity.window_seconds + 1, force=True)
            anomaly.due_second_looks(last_ts + 60)
            ctx.log.append("annotate_auto.session_end", ACTOR_AUTO, {"day": day, "frames": cap.frames})
            if stop:
                break
        info.update({"frames": cap.frames, "person_boxes": len(cap.persons), "object_boxes": len(cap.objects),
                     "invalid_boxes_dropped": cap.invalid_boxes, "tracklets": reid.stats["tracklets"],
                     "verdicts": {k: reid.stats[k] for k in ("known", "unknown", "ambiguous")}, "purity_splits": reid.stats["purity_splits"],
                     "events": len(anomaly.events)})
    return cap, reid, anomaly, perception


def _produced(kind: str, name: str, model: Optional[str] = None) -> dict[str, Any]:
    out = {"kind": kind, "name": name, "version": f"parallax-{__version__}"}
    if model:
        out["model"] = model
    return out


def _bucket(ts_s: float, chunk_s: float) -> int:
    return int(ts_s // chunk_s)


def build_event_records(ctx: Context, cap: _Capture, opts: AutoOptions) -> dict[str, Any]:
    """Clip chunk records and tracklet records, stored and indexed so that labels can point at them."""
    s = ctx.settings
    dc = s.data_class
    docs = ctx.store.query("tracklet", limit=1_000_000, newest_first=False)
    by_key: dict[tuple[str, int], list[tuple[float, float, str]]] = {}
    for d in docs:
        by_key.setdefault((d["camera_id"], d["local_track_id"]), []).append((d["start_ts"], d["end_ts"], d["tracklet_id"]))

    def tracklet_of(p: dict[str, Any]) -> Optional[str]:
        for a, b, tid in by_key.get((p["camera_id"], p["local"]), []):
            if a - 1e-6 <= p["ts"] <= b + 1e-6:
                return tid
        return None

    for p in cap.persons:
        p["tracklet_id"] = tracklet_of(p)
        src = cap.source_for(p["camera_id"], p["ts"])
        p["t_s"] = round(p["frame"] / src.fps, 3) if src else round(p["ts"], 3)
        p["fps"] = src.fps if src else 0.0
    chunk_objects: dict[tuple[str, int], dict[tuple[str, int], dict[str, Any]]] = {}
    for o in cap.objects:
        osrc = cap.source_for(o["camera_id"], o["ts"])
        o["t_s"] = round(o["frame"] / osrc.fps, 3) if osrc else round(o["ts"], 3)
        chunk_objects.setdefault((o["video_id"], _bucket(o["t_s"], opts.chunk_s)), {}).setdefault(
            (o["camera_id"], o["local"]), {"camera_id": o["camera_id"], "object_track": o["local"], "label": o["label"], "ts": o["ts"]})
    chunks: dict[tuple[str, int], dict[str, list]] = {}
    for key in chunk_objects:
        chunks.setdefault(key, {})  # a chunk with an object and no person still gets a record
    per_tracklet: dict[str, list[dict[str, Any]]] = {}
    for p in cap.persons:
        tid = p["tracklet_id"] or f"{p['camera_id']}:{p['local']}:{p['frame']}"
        p["_tid"] = tid
        chunks.setdefault((p["video_id"], _bucket(p["t_s"], opts.chunk_s)), {}).setdefault(tid, []).append(p)
        if p["tracklet_id"]:
            per_tracklet.setdefault(tid, []).append(p)

    def rows_of(ps: list[dict[str, Any]]) -> list[tuple[float, float, float, float, float]]:
        return [(q["t_s"], *q["bbox"]) for q in ps]

    records: dict[str, dict[str, Any]] = {}
    chunk_record: dict[tuple[str, int], str] = {}
    tracklet_record: dict[str, str] = {}
    doc_by_id = {d["tracklet_id"]: d for d in docs}
    for (vid, n), tracks in sorted(chunks.items()):
        first = next(iter(next(iter(tracks.values()))), None) if tracks else next(iter(chunk_objects[(vid, n)].values()))
        cam = first["camera_id"]
        src = cap.source_for(cam, first["ts"])
        t0, t1 = n * opts.chunk_s, (n + 1) * opts.chunk_s
        ref = {"video_id": vid, "clip_id": f"{vid}#c{n}", "start_s": float(t0), "end_s": float(t1)}
        start_time = local(src.start_ts + t0).isoformat() if src else None
        summaries = []
        for tid, ps in tracks.items():
            attrs = {} if tid in doc_by_id else {"tracklet": False}
            summaries.append(track_summary(tid, cam, rows_of(ps), ps[0]["fps"] or 1.0, attrs))
        rec = build_record("clip", [ref], scene_summary(cam, s.site, start_time, s.annotation.camera_profiles.get(cam)), summaries, dc, s.site,
                           objects=[{k: v for k, v in o.items() if k != "ts"} for o in chunk_objects.get((vid, n), {}).values()],
                           built_by={"perception": "annotate_auto", "chunk_s": opts.chunk_s})
        records[rec["record_id"]] = rec
        chunk_record[(vid, n)] = rec["record_id"]
    for tid, ps in per_tracklet.items():
        d = doc_by_id[tid]
        src = cap.source_for(d["camera_id"], d["start_ts"])
        attrs = {k: v for k, v in (d.get("attributes") or {}).items() if k in ("crop_quality", "appearance_terms")}
        ref = {"tracklet_id": tid, "video_id": ps[0]["video_id"], "start_s": min(q["t_s"] for q in ps), "end_s": max(q["t_s"] for q in ps)}
        start_time = local(d["start_ts"]).isoformat()
        rec = build_record("tracklet", [ref], scene_summary(d["camera_id"], s.site, start_time, s.annotation.camera_profiles.get(d["camera_id"])),
                           [track_summary(tid, d["camera_id"], rows_of(ps), ps[0]["fps"] or 1.0, attrs)], dc, s.site,
                           built_by={"perception": "annotate_auto"})
        records[rec["record_id"]] = rec
        tracklet_record[tid] = rec["record_id"]
    for rid, rec in records.items():
        ctx.store.put("event_record", rid, rec, camera_id=rec["scene"].get("camera_id"), status=rec["data_class"])
    return {"records": records, "chunk_record": chunk_record, "tracklet_record": tracklet_record, "per_tracklet": per_tracklet,
            "docs": docs}


def _frame_labels(cap: _Capture, er: dict[str, Any], opts: AutoOptions, perception: Any) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"person_box": [], "track": [], "pose": [], "object": []}
    det = getattr(getattr(perception, "detector", None), "name", "cached perception")
    pose_name = getattr(getattr(perception, "pose", None), "name", "cached perception")
    det_by = _produced("dataset" if "sidecar" in det else "model", det)
    if "sidecar" in det:
        det_by["note"] = "ground truth boxes shipped beside the video, not a detector output"
    pose_by = _produced("dataset" if pose_name == "sidecar" else "model", pose_name)
    for p in cap.persons:
        er_id = er["chunk_record"].get((p["video_id"], _bucket(p["t_s"], opts.chunk_s)))
        src: dict[str, Any] = {"video_id": p["video_id"], "camera_id": p["camera_id"], "frame": p["frame"], "t_s": p["t_s"]}
        if p["tracklet_id"]:
            src["tracklet_id"] = p["tracklet_id"]
        common = {"schema_version": SCHEMA_VERSION, "source": src, "event_record_id": er_id, "status": "auto", "bbox": p["bbox"], "score": p["score"]}
        out["person_box"].append({"type": "person_box", "produced_by": det_by, **common})
        out["track"].append({"type": "track", "track_id": p["local"], "produced_by": _produced("rule", f"tracker:{perception.cfg.tracker}" if hasattr(perception, "cfg") else "cached tracker"), **common})
        if p["kps"] and len(p["kps"]) == 17:
            out["pose"].append({"type": "pose", "keypoints": p["kps"], "produced_by": pose_by, **common})
    for o in cap.objects:
        er_id = er["chunk_record"].get((o["video_id"], _bucket(o["t_s"], opts.chunk_s)))
        out["object"].append({"type": "object", "schema_version": SCHEMA_VERSION, "bbox": o["bbox"], "object_class": OBJECT_CLASS_MAP.get(o["label"], "other"),
                              "source": {"video_id": o["video_id"], "camera_id": o["camera_id"], "frame": o["frame"]}, "score": o["score"],
                              "event_record_id": er_id, "status": "auto", "produced_by": det_by})
    return out


def _tracklet_labels(ctx: Context, cap: _Capture, er: dict[str, Any], withheld: list[dict[str, Any]], reid: Any) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"identity": [], "tracklet_purity": [], "attributes": [], "description": []}
    reid_by = _produced("model", f"module2:{reid.embedder.name}+{reid.gait.name}")
    provisional = {d["global_id"]: bool(d.get("provisional")) for d in ctx.store.query("identity", limit=1_000_000) if d.get("global_id")}
    for d in er["docs"]:
        tid = d["tracklet_id"]
        rid = er["tracklet_record"].get(tid)
        if rid is None:
            continue
        ref = er["records"][rid]["unit"]["refs"][0]
        src = {"tracklet_id": tid, "video_id": ref["video_id"], "camera_id": d["camera_id"], "start_s": ref["start_s"], "end_s": ref["end_s"]}
        verdict = d.get("verdict")
        iv = (d.get("attributes") or {}).get("identity") or {}
        td = cap.tracklet_data.get(tid)
        reliability = {"appearance": round(td.appearance_reliability, 3) if td else None, "gait": round(td.gait_reliability, 3) if td else None,
                       "route": (iv.get("channels") or {}).get("route")}
        if d.get("global_id"):
            out["identity"].append({"type": "identity", "schema_version": SCHEMA_VERSION, "identity": d["global_id"], "verdict": verdict,
                                    "score": iv.get("score"), "margin": iv.get("margin"), "reliability": reliability,
                                    "provisional": provisional.get(d["global_id"], False), "source": src, "event_record_id": rid,
                                    "status": "proposed", "produced_by": reid_by})
        else:
            withheld.append({"tracklet_id": tid, "event_record_id": rid, "verdict": verdict, "candidates": iv.get("candidates", [])[:3],
                             "reason": "the verdict is ambiguous, so no pseudonymous id was assigned; a person decides"})
        cuts = cap.purity_cuts.get(tid)
        pure = not cuts
        purity = {"type": "tracklet_purity", "schema_version": SCHEMA_VERSION, "pure": pure, "source": src, "event_record_id": rid,
                  "status": "proposed", "produced_by": _produced("rule", "tracklet_purity_check")}
        if not pure:
            purity["switch_frames"] = cuts
            purity["note"] = "the track was cut where its appearance jumped for two observations in a row, near another person"
        out["tracklet_purity"].append(purity)
        terms = (d.get("attributes") or {}).get("appearance_terms") or {}
        attrs: dict[str, str] = {}
        for slot, key in (("upper", "upper_colour"), ("lower", "lower_colour")):
            top = (terms.get(slot) or [])
            if top and top[0][1] >= 0.2:
                attrs[key] = str(top[0][0])
        if attrs:
            out["attributes"].append({"type": "attributes", "schema_version": SCHEMA_VERSION, "attributes": attrs, "source": src, "event_record_id": rid,
                                      "status": "proposed", "produced_by": _produced("rule", "foreground_colour_from_crops")})
            parts = []
            if "upper_colour" in attrs:
                parts.append(f"a {attrs['upper_colour']} upper garment")
            if "lower_colour" in attrs:
                parts.append(f"{attrs['lower_colour']} lower garment")
            out["description"].append({"type": "description", "schema_version": SCHEMA_VERSION, "text": "A person wearing " + " and ".join(parts) + ".",
                                       "source": src, "event_record_id": rid, "status": "proposed",
                                       "produced_by": _produced("rule", "template_from_colour_attributes")})
    return out


def _anomaly_labels(anomaly: Any, cap: _Capture, er: dict[str, Any], opts: AutoOptions) -> list[dict[str, Any]]:
    out = []
    for ev in anomaly.events.values():
        src = cap.source_for(ev.camera_id, ev.ts_start)
        if src is None:
            continue
        t0, t1 = round(ev.ts_start - src.start_ts, 2), round(max(ev.ts_end, ev.ts_start) - src.start_ts, 2)
        cls = EVENT_KIND_TO_CLASS.get(ev.kind, "unknown")
        sev = label_severity(ev.severity.value)
        rec: dict[str, Any] = {"type": "anomaly", "schema_version": SCHEMA_VERSION, "class": cls if sev else NORMAL, "source": {
            "video_id": src.video_id, "camera_id": ev.camera_id, "start_s": max(0.0, t0), "end_s": max(0.0, t1)},
            "event_record_id": er["chunk_record"].get((src.video_id, _bucket(max(0.0, t0), opts.chunk_s))), "status": "proposed",
            "produced_by": _produced("rule", f"cascade_tier{ev.tier}:{ev.kind}", anomaly.fall.name),
            "score": ev.score, "tier2": ev.payload.get("tier2")}
        if sev:
            rec["severity"] = sev
        actors = [t for t in ev.tracklet_ids if t]
        if actors:
            rec["actor_tracklets"] = actors
        out.append(rec)
    return out


def _engine_labels(ctx: Context, spec: LabelTaskSpec, ids: list[str], status_when_auto: str = "auto") -> list[dict[str, Any]]:
    """The labels the engine proposed for ``ids``. Anomaly labels are always ``proposed``."""
    out = []
    for iid in ids:
        p = ctx.store.get("proposal", f"p-{iid}")
        item = ctx.store.get("annotation_item", iid)
        if not p or not p.get("label_record"):
            continue
        lab = dict(p["label_record"])
        lab["status"] = status_when_auto if (item["status"] == "auto_accepted" and not spec.is_anomaly) else "proposed"
        lab["produced_by"] = {**lab["produced_by"], "version": f"parallax-{__version__}"}
        out.append(lab)
    return out


def _vlm_spec(spec: LabelTaskSpec, model: Optional[str]) -> LabelTaskSpec:
    """The same task proposed by a model on the lab server, judged by its rule checks only."""
    step = dataclasses.replace(spec.proposer, backend="openai_compatible", model=model or spec.proposer.model)
    return dataclasses.replace(spec, proposer=step, judge=None)


def collect_human_labels(ctx: Context, specs: list[LabelTaskSpec]) -> dict[str, list[dict[str, Any]]]:
    """Labels that a person decided, from stored reviews. Simulated reviews are not a person and are left out."""
    out: dict[str, list[dict[str, Any]]] = {}
    for spec in specs:
        for item in items_of(ctx, spec.name):
            reviews = [r for r in ctx.store.query("review", status=item["item_id"], limit=10_000) if not r.get("undone") and not r.get("simulated")]
            if item["status"] == "auto_accepted" or not reviews:
                continue
            final, how = final_label_of(ctx, item["item_id"])
            if final is None or how == "pending":
                continue
            rec = ctx.store.get("event_record", item["record_id"])
            who = next((r for r in reversed(sorted(reviews, key=lambda r: r["ts"])) if r["final_label"] == final), reviews[-1])["annotator"]
            p = ctx.store.get("proposal", f"p-{item['item_id']}")
            sev = "medium" if spec.is_anomaly and final != NORMAL else None
            lab = label_record(spec, rec, final, {"kind": "human", "name": who, "version": "review-screen"}, p["label_record"].get("derived_from", {}), sev)
            if lab:
                lab["status"] = "human_final"
                out.setdefault(spec.label_type, []).append(lab)
    return out


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(canonical_json(r) + "\n")


def run_auto(opts: AutoOptions) -> dict[str, Any]:
    """Run every stage and write labels, records and the manifest. Returns the manifest."""
    started = time.time()
    ctx, windows, skipped_videos = _prepare(opts)
    st = _Stages(ctx)
    for sk in skipped_videos:
        st.skip(sk["item"], sk["reason"])
    ctx.log.append("annotate_auto.start", ACTOR_AUTO, {"site": ctx.settings.site, "data_class": ctx.settings.data_class,
                                                       "videos": len(ctx.settings.cameras), "window": [opts.start_s, opts.end_s], "schema": SCHEMA_VERSION})
    cap, reid, anomaly, perception = run_perception(ctx, opts, windows, st, skipped_videos)
    for sk in skipped_videos:
        if sk not in st.skipped:
            st.skip(sk["item"], sk["reason"])
    models = st.rows[0]
    models["stand_ins"] = [name for name, standin in (
        ("appearance embedder", ctx.bundle_dir("reid", "appearance") is None), ("gait encoder", ctx.bundle_dir("reid", "gait") is None),
        ("fall specialist", ctx.bundle_dir("anomaly", "fall") is None), ("search text-image matcher", ctx.bundle_dir("search", "text_image") is None),
        ("detector is ground truth boxes", "sidecar" in str(models.get("detector")))) if standin]
    if not any(p["kps"] for p in cap.persons):
        st.skip("pose labels", f"no keypoints were produced: perception.pose is {models['pose']!r} and the footage ships none; set pose: rtmpose on a machine with rtmlib")
    if not cap.objects:
        st.skip("object labels", "the detector produced no carried objects (backpack, handbag, suitcase) on this footage")

    with st.run("event_records") as info:
        er = build_event_records(ctx, cap, opts)
        info.update({"clip_records": len(er["chunk_record"]), "tracklet_records": len(er["tracklet_record"])})
    labels: dict[str, list[dict[str, Any]]] = {t: [] for t in LABEL_TYPES}
    withheld: list[dict[str, Any]] = []
    with st.run("frame_and_tracklet_labels") as info:
        for t, rows in {**_frame_labels(cap, er, opts, perception), **_tracklet_labels(ctx, cap, er, withheld, reid)}.items():
            labels[t] += rows
        labels["anomaly"] += _anomaly_labels(anomaly, cap, er, opts)
        info["withheld_ambiguous_identities"] = len(withheld)

    specs_run: list[LabelTaskSpec] = []
    with st.run("engine_proposers_judge_routing") as info:
        from parallax.pipelines.annotation.records import pair_records_from_store

        pair_spec = _spec(opts, "identity_pair")
        pairs, _gold = pair_records_from_store(ctx, max_pairs=opts.max_pairs, seed=opts.seed)  # gold stays here and is never exported
        if pairs:
            res = run_task(ctx, pair_spec, pairs)
            labels["identity_pair"] += _engine_labels(ctx, pair_spec, res["item_ids"])
            specs_run.append(pair_spec)
            info["identity_pair"] = res["counts"]
        else:
            st.skip("identity_pair", "fewer than two tracklets on different cameras with appearance vectors, so no pair exists")
        clip_spec = _spec(opts, "event_anomaly")
        clips = [r for r in er["records"].values() if r["unit"]["kind"] == "clip"]
        if clips:
            res = run_task(ctx, clip_spec, clips)
            labels["anomaly"] += _engine_labels(ctx, clip_spec, res["item_ids"])
            specs_run.append(clip_spec)
            info["event_anomaly"] = res["counts"]
        if opts.vlm_base_url:
            from parallax.pipelines.annotation.records import thumb_images

            backend = OpenAICompatBackend(opts.vlm_base_url, tuple(ctx.settings.agent.lab_hosts))
            tracklets = [r for r in er["records"].values() if r["unit"]["kind"] == "tracklet"]
            for name in opts.vlm_tasks or VLM_TASKS:
                spec = _vlm_spec(_spec(opts, name), opts.vlm_model)
                res = run_task(ctx, spec, tracklets, {"proposer": backend}, thumb_images(ctx))
                new_labels = _engine_labels(ctx, spec, res["item_ids"])
                labels[spec.label_type] += new_labels
                specs_run.append(spec)
                info[name] = res["counts"]
                if name == "attribute_coverage_level":
                    from parallax.pipelines.evaluation.attire import ingest_attribute_proposals

                    info["attire_tags"] = ingest_attribute_proposals(ctx, new_labels)
        else:
            for name in VLM_TASKS:
                st.skip(name, "no vision language model server was given (--vlm-base-url); these specs need Qwen3-VL on the lab network, "
                              "and no GPU or server is available to run them here")
        st.skip("outfit_id on identity labels", "outfit segmentation is not exported; Module 2 keeps outfit profiles inside the gallery only")
        st.skip("object owner_tracklet", "no model links a carried object to its owner outside the abandoned object rule")
        st.skip("judge model", "judges ran their rule checks only; the model judge in each spec needs a GPU or a lab server")

    queue = None
    with st.run("review_queue") as info:
        try:
            if specs_run:
                queue = build_queue(ctx, specs_run, opts.queue_size, opts.seed, "auto")
                info.update({"queue_id": queue["queue_id"], "items": len(queue["item_ids"]), "counts": queue["counts"]})
        except QueueError as e:
            info["note"] = str(e)

    human = collect_human_labels(ctx, specs_run)
    if human.get("attributes"):
        from parallax.pipelines.evaluation.attire import ingest_attribute_labels

        ingest_attribute_labels(ctx, human["attributes"])
    return _finish(ctx, opts, st, labels, human, withheld, er, cap, queue, started)


def _finish(ctx: Context, opts: AutoOptions, st: _Stages, labels: dict[str, list[dict[str, Any]]], human: dict[str, list[dict[str, Any]]],
            withheld: list[dict[str, Any]], er: dict[str, Any], cap: _Capture, queue: Optional[dict[str, Any]], started: float) -> dict[str, Any]:
    out = Path(opts.out)
    for rows in labels.values():
        for r in rows:
            if r["type"] == "anomaly":
                r["status"] = "proposed"  # an anomaly label is never accepted automatically
            if r["status"] not in MACHINE_STATUSES:
                raise AutoError(f"machine label with status {r['status']!r}; only a person's label may be human_final")
            if not r.get("event_record_id"):
                raise AutoError(f"a {r['type']} label has no event_record_id")
    files: dict[str, Any] = {}
    with st.run("export_and_validate") as info:
        for folder, group in (("machine", labels), ("human", human)):
            for t, rows in group.items():
                if not rows:
                    if folder == "machine":
                        reason = ("search_query is an operator question with known positives, so a machine cannot write it from video alone"
                                  if t == "search_query" else f"no {t} label was produced on this footage")
                        if not any(sk["item"].startswith(t) for sk in st.skipped):
                            st.skip(f"{t} labels", reason)
                    continue
                path = out / "labels" / folder / f"{t}.jsonl"
                _write(path, rows)
                n = validate_label_file(path)
                by_status: dict[str, int] = {}
                for r in rows:
                    by_status[r["status"]] = by_status.get(r["status"], 0) + 1
                files[f"labels/{folder}/{t}.jsonl"] = {"type": t, "count": n, "by_status": by_status, "sha256": sha256_file(path), "validated": True}
        # Every record the engine stored too (pair records), so each label's event_record_id resolves in this file.
        _write(out / "event_records.jsonl", sorted(ctx.store.query("event_record", limit=1_000_000, newest_first=False), key=lambda r: r["record_id"]))
        _write(out / "withheld.jsonl", withheld)
        for name in ("event_records.jsonl", "withheld.jsonl"):
            files[name] = {"count": sum(1 for _ in (out / name).open(encoding="utf-8")), "sha256": sha256_file(out / name)}
        info["files"] = len(files)
    chain = ctx.log.verify()
    models = st.rows[0]
    manifest = {
        "schema_version": SCHEMA_VERSION, "code_version": __version__, "site": ctx.settings.site, "data_class": ctx.settings.data_class,
        "started_at": dt.datetime.fromtimestamp(started).isoformat(timespec="seconds"), "seconds": round(time.time() - started, 1),
        "window": {"start_s": opts.start_s, "end_s": opts.end_s, "max_videos": opts.max_videos, "max_frames": opts.max_frames,
                   "sample_fps": ctx.settings.perception.sample_fps},
        "videos": [{"video_id": s.video_id, "camera_id": s.camera_id} for s in cap.sources],
        "frames_processed": cap.frames, "models": {k: v for k, v in models.items() if k not in ("stage", "status")},
        "stages": [r for r in st.rows[1:]], "skipped": st.skipped, "files": files,
        "counts": {k.split("/")[-1].replace(".jsonl", "") + ("_human" if "/human/" in k else ""): v["count"] for k, v in files.items() if k.startswith("labels/")},
        "queue": {"queue_id": queue["queue_id"], "items": len(queue["item_ids"])} if queue else None,
        "withheld_ambiguous_identities": len(withheld),
        "event_log": {"path": str(Path(ctx.settings.store.eventlog_path)), "records": chain.get("records", chain.get("n")), "chain_ok": chain.get("ok"), "head": ctx.log.head},
        "notes": ["Machine labels are in labels/machine, labels from a person are in labels/human and are never mixed.",
                  "Anomaly labels are always proposed. Identity labels are proposed because identity is finalised by a person.",
                  "Counts on footage that ships ground truth boxes describe the pipeline, not detector accuracy."],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str), encoding="utf-8")
    ctx.log.append("annotate_auto.done", ACTOR_AUTO, {"counts": manifest["counts"], "skipped": len(st.skipped)})
    return manifest
