"""Admin screens for the pipeline tools that used to be command line only.

Endpoints, all under ``/api/pipeline`` and all for administrators:

* ``GET /overview``: sites that can be run, recent jobs, CVAT status and companion prior status
* ``POST /auto``: start ``parallax annotate auto`` as a background job; ``GET /jobs`` and ``GET /jobs/{id}`` follow it
* ``POST /cvat/push`` (a background job), ``POST /cvat/pull`` and ``GET /cvat/clips``: send a clip and its
  Stage 1 tracks to CVAT, and bring the corrected tracks back with their ids
* ``GET /companions`` and ``POST /companions/enable``: the companion prior's edges and its switch

Every start, finish and switch is written to the hash-chained event log. A site file that says
``data_class: campus`` keeps the campus rules: the job code refuses model hosts outside the lab network.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter, Body, Depends, HTTPException

from parallax.core.sitetime import in_zone
from parallax.api.auth import requirer

SITES_DIR = Path("configs/sites")
AUTO_OUT = Path("runs/auto")
CVAT_WORK = Path("runs/work/cvat")
MAX_PUSH_SECONDS = 600.0


def _sites() -> list[str]:
    return sorted(p.as_posix() for p in SITES_DIR.glob("*.yaml") if not p.name.endswith("_cameras.yaml") and not p.name.endswith("_offsets.yaml"))


def pipeline_router(ctx: Any) -> APIRouter:
    router = APIRouter(prefix="/api/pipeline")
    require = requirer(ctx)
    jobs: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()

    def start_job(kind: str, label: str, fn: Callable[[], dict[str, Any]], by: str) -> dict[str, Any]:
        with lock:
            running = next((j for j in jobs.values() if j["status"] == "running" and j["kind"] == kind), None)
            if running:
                raise HTTPException(status_code=409, detail=f"A {kind} job is already running ({running['job_id']}). Wait for it to finish.")
            job = {"job_id": f"{kind}-{uuid.uuid4().hex[:8]}", "kind": kind, "label": label, "status": "running", "started": time.time(), "finished": None, "by": by, "result": None, "error": None}
            jobs[job["job_id"]] = job
        ctx.log.append("pipeline.job_started", "pipeline_api", {"job_id": job["job_id"], "kind": kind, "label": label, "by": by})

        def run() -> None:
            status = "done"
            try:
                result = fn()
            except Exception as e:  # noqa: BLE001 - a failed job is reported to the admin with its message
                status = "failed"
                job["error"] = f"{type(e).__name__}: {e}"
                job["trace"] = traceback.format_exc(limit=4)
            else:
                job["result"] = result
            job["finished"] = time.time()
            # The log entry is written before the status flips to its final value, so a caller
            # that polls the job and sees anything other than "running" can trust that the matching
            # pipeline.job_finished entry is already in the log.
            ctx.log.append("pipeline.job_finished", "pipeline_api", {"job_id": job["job_id"], "status": status, "error": job["error"]})
            job["status"] = status

        threading.Thread(target=in_zone(ctx.settings.timezone, run), name=job["job_id"], daemon=True).start()
        return job

    def cvat_state() -> dict[str, Any]:
        from parallax.pipelines.annotation import cvat as cv

        cfg = ctx.settings.annotation.cvat
        out: dict[str, Any] = {"base_url": cfg.base_url, "configured": False, "reachable": False, "note": ""}
        try:
            resolved = cv.resolve_config(ctx.settings)
            out["configured"] = True
        except Exception as e:  # noqa: BLE001
            out["note"] = str(e)
            return out
        try:
            import httpx

            r = httpx.get(resolved.base_url.rstrip("/") + "/api/server/about", timeout=3.0)
            out["reachable"] = r.status_code < 500
            if r.status_code >= 500:
                out["note"] = f"CVAT answered with status {r.status_code}."
        except Exception as e:  # noqa: BLE001
            out["note"] = f"CVAT is not answering at {resolved.base_url}: {type(e).__name__}. Start it with docker compose, see docs/CVAT.md."
        return out

    def companion_state() -> dict[str, Any]:
        edges = ctx.store.query("companion_edge", limit=100_000)
        return {"enabled": bool(ctx.settings.reid.companion_prior), "edges": len(edges), "min_days": ctx.settings.reid.companion_min_days,
                "persistent": False}

    @router.get("/overview")
    def overview(user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        return {"sites": _sites(), "current_site": ctx.settings.site, "jobs": sorted(jobs.values(), key=lambda j: -j["started"])[:15],
                "cvat": cvat_state(), "companion": companion_state()}

    @router.get("/jobs")
    def list_jobs(user: dict[str, Any] = Depends(require("admin"))) -> list[dict[str, Any]]:
        return sorted(jobs.values(), key=lambda j: -j["started"])[:30]

    @router.get("/jobs/{job_id}")
    def one_job(job_id: str, user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="No such job.")
        return jobs[job_id]

    @router.post("/auto")
    def run_auto_job(body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        from parallax.pipelines.annotation.auto import AutoOptions, run_auto

        site = str(body.get("site", ""))
        if site not in _sites():
            raise HTTPException(status_code=400, detail="Choose one of the site files offered.")

        def num(key: str, default: Optional[float], cast: Callable[[Any], Any] = float) -> Any:
            v = body.get(key)
            if v in (None, ""):
                return default
            try:
                return cast(v)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"{key} must be a number.")

        name = "".join(ch for ch in str(body.get("name") or time.strftime("run-%Y%m%d-%H%M%S")) if ch.isalnum() or ch in "-_")[:50] or "run"
        opts = AutoOptions(
            site=site, out=AUTO_OUT / name, start_s=num("start_s", 0.0), end_s=num("end_s", None), max_videos=num("max_videos", None, int),
            max_frames=num("max_frames", None, int), chunk_s=num("chunk_s", 60.0), max_pairs=num("max_pairs", 300, int),
            queue_size=num("queue_size", 200, int), sample_fps=num("sample_fps", None),
            vlm_base_url=(str(body["vlm_base_url"]) if body.get("vlm_base_url") else None))
        job = start_job("auto", f"annotate auto on {site}", lambda: _summary(run_auto(opts), opts.out), user["pseudonym"])
        return job

    def _summary(manifest: dict[str, Any], out: Path) -> dict[str, Any]:
        return {"out": out.as_posix(), "counts": manifest.get("counts"), "skipped": manifest.get("skipped"),
                "models": (manifest.get("stages") or [{}])[0].get("stand_ins") if manifest.get("stages") else None,
                "manifest": (out / "manifest.json").as_posix()}

    @router.post("/cvat/push")
    def cvat_push(body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        import cv2

        from parallax.pipelines.annotation import cvat as cv
        from parallax.pipelines.data.annotate import make_annotator

        video = Path(str(body.get("video", "")))
        clip_id = "".join(ch for ch in str(body.get("clip_id", "")) if ch.isalnum() or ch in "-_")[:60]
        if not video.is_file() or not clip_id:
            raise HTTPException(status_code=400, detail="Give an existing video file and a clip id made of letters, digits, dash or underscore.")
        start_s, end_s = float(body.get("start_s") or 0.0), float(body.get("end_s") or 0.0)
        annotator = str(body.get("annotator") or "perception")
        if annotator not in ("motion", "perception", "grounded_sam2"):
            raise HTTPException(status_code=400, detail="The annotator must be motion, perception or grounded_sam2.")
        stride = max(1, int(body.get("stride") or 5))

        def work() -> dict[str, Any]:
            from parallax.pipelines.data.annotate import write_mot

            cap = cv2.VideoCapture(str(video))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            end = end_s or n_total / fps
            if end - start_s > MAX_PUSH_SECONDS:
                raise ValueError(f"A clip sent to CVAT may be at most {int(MAX_PUSH_SECONDS)} seconds. Choose a shorter window.")
            first, last = int(start_s * fps), int(end * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            ann = make_annotator(annotator, {"stride": stride} if annotator == "perception" else None)
            ann.start(fps / stride, (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
            for idx in range(first, last):
                ok, frame = cap.read()
                if not ok:
                    break
                if (idx - first) % stride == 0:
                    ann.update(frame)
            cap.release()
            rows = ann.finish()
            work_dir = CVAT_WORK
            work_dir.mkdir(parents=True, exist_ok=True)
            clip = {"clip_id": clip_id, "video_id": video.stem, "start_s": start_s, "end_s": end, "fps": fps, "start_frame": first, "end_frame": last}
            client = cv.CvatClient(**vars(cv.resolve_config(ctx.settings)))
            manifest = cv.prepare_clip(clip, video, rows, work_dir, ctx.store, ctx.log, {"annotator": annotator, "stride": stride, "by": user["pseudonym"]},
                                       max_width=ctx.settings.annotation.cvat.proxy_width, label=ctx.settings.annotation.cvat.label)
            task = cv.push_clip(client, manifest, work_dir, ctx.store, ctx.log)
            return {"clip_id": clip_id, "task": task, "url": f"{ctx.settings.annotation.cvat.base_url.rstrip('/')}/tasks/{task}", "tracks": manifest["tracks"], "boxes": manifest["boxes"]}

        return start_job("cvat_push", f"send {clip_id} to CVAT", work, user["pseudonym"])

    @router.post("/cvat/pull")
    def cvat_pull(body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        from parallax.pipelines.annotation import cvat as cv

        clip_id = str(body.get("clip_id", ""))
        if not clip_id:
            raise HTTPException(status_code=400, detail="Say which clip to bring back.")
        try:
            client = cv.CvatClient(**vars(cv.resolve_config(ctx.settings)))
            return cv.import_corrected(client, clip_id, ctx.store, ctx.log, user["pseudonym"])
        except Exception as e:  # noqa: BLE001 - CVAT errors are shown to the admin as they are
            raise HTTPException(status_code=502, detail=str(e))

    @router.get("/cvat/clips")
    def cvat_clips(user: dict[str, Any] = Depends(require("admin"))) -> list[dict[str, Any]]:
        from parallax.pipelines.annotation.cvat import TRACK_KIND

        seen: dict[str, dict[str, Any]] = {}
        for d in ctx.store.query(TRACK_KIND, limit=200_000):
            c = seen.setdefault(d["clip_id"], {"clip_id": d["clip_id"], "tracks": 0, "auto": 0, "corrected": 0, "new": 0})
            c["tracks"] += 1
            origin = d.get("origin", "auto")
            if origin in c:
                c[origin] += 1
        return sorted(seen.values(), key=lambda c: c["clip_id"])

    @router.get("/companions")
    def companions(user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        cfg = ctx.settings.reid
        rows = []
        for d in ctx.store.query("companion_edge", limit=100_000):
            by_day = d.get("seconds_by_day") or {}
            rows.append({"a": d["a"], "b": d["b"], "days": len(by_day), "seconds": round(sum(by_day.values()), 1),
                         "counts": len(by_day) >= cfg.companion_min_days})
        rows.sort(key=lambda r: (-r["days"], -r["seconds"]))
        return {**companion_state(), "rows": rows[:200],
                "note": "Pseudonymous ids only. An edge means two identities were seen walking together. It is used inside matching as a bounded hint, never shown to operators as a relationship and never used alone to name anyone."}

    @router.post("/companions/enable")
    def companions_enable(body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        on = bool(body.get("enabled"))
        ctx.settings.reid.companion_prior = on
        ctx.log.append("pipeline.companion_prior_switched", "pipeline_api", {"enabled": on, "by": user["pseudonym"]})
        return companion_state()

    return router
