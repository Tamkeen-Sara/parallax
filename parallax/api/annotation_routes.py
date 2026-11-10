"""Sign in and the annotation review endpoints (plan Task 2.3).

Endpoints, all under ``/api``:

* ``GET /annotate/studies``: the studies the caller takes part in
* ``GET /annotate/next?study_id=``: the caller's next item, with no gold flag and no queue reason
* ``POST /annotate/submit``: an action, a label and the input event times
* ``POST /annotate/undo``: revert the caller's last action
* ``GET /annotate/media/{item_id}/{index}``: an evidence image, heads blurred only when ``annotation.blur_faces`` is on; ``reveal`` needs
  a reason, is allowed only by tasks whose spec says so, and is logged
* ``GET /annotate/disagreements`` and ``POST /annotate/adjudicate``: adjudicators only
* ``GET /annotate/dashboard`` and ``GET /annotate/export``: admins only

Every action reaches the hash-chained event log through the engine.
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response

from parallax.api.auth import requirer, session_for
from parallax.core.privacy import blur_heads
from parallax.pipelines.annotation import review_service as rs
from parallax.pipelines.annotation.engine import EngineError
from parallax.pipelines.annotation.spec import LabelTaskSpec, SpecError, load_specs


def media_entries(ctx: Any, item_id: str) -> list[tuple[int, str]]:
    """Evidence images for an item as (track number, ref). A tracklet contributes its crop strip,
    which the screen plays, or its single thumbnail when it has no strip."""
    item = ctx.store.get("annotation_item", item_id)
    if item is None:
        return []
    out: list[tuple[int, str]] = []
    for k, ref in enumerate(item["unit"]["refs"]):
        doc = ctx.store.get("tracklet", ref.get("tracklet_id", "")) if ref.get("tracklet_id") else None
        if not doc:
            continue
        refs = doc.get("crop_refs") or ([doc["thumb_ref"]] if doc.get("thumb_ref") else [])
        out.extend((k, r) for r in refs)
    return out


def media_refs(ctx: Any, item_id: str) -> list[str]:
    return [r for _, r in media_entries(ctx, item_id)]


def annotation_router(ctx: Any, specs: Optional[dict[str, LabelTaskSpec]] = None, export_dir: str = "runs/annotation/exports") -> APIRouter:
    router = APIRouter(prefix="/api")
    require = requirer(ctx)
    try:
        task_specs = specs if specs is not None else load_specs()
    except SpecError:
        task_specs = {}

    def has_recording(camera_id: str) -> bool:
        return any(c.camera_id == camera_id and "://" not in c.source for c in ctx.settings.cameras)

    def media(item_id: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"kind": "image", "track": k, "url": f"/api/annotate/media/{item_id}/{i}"}
                                     for i, (k, _) in enumerate(media_entries(ctx, item_id))]
        item = ctx.store.get("annotation_item", item_id)
        for k, ref in enumerate(item["unit"]["refs"] if item else []):
            doc = ctx.store.get("tracklet", ref.get("tracklet_id", "")) if ref.get("tracklet_id") else None
            if doc and has_recording(doc["camera_id"]):
                out.append({"kind": "clip", "track": k, "url": f"/api/annotate/clip/{item_id}/{k}"})
        return out

    def fail(e: Exception, code: int = 400) -> HTTPException:
        return HTTPException(status_code=code, detail=str(e))

    @router.get("/annotate/studies")
    def studies(user: dict[str, Any] = Depends(require("annotator", "adjudicator"))) -> list[dict[str, Any]]:
        out = []
        for s in ctx.store.query("study", status="open", limit=200):
            if user["pseudonym"] in s["annotators"] or "admin" in user["roles"] or "adjudicator" in user["roles"]:
                mine = s["assignment"].get(user["pseudonym"], [])
                done = sum(1 for a in mine if rs._mine(ctx, a["item_id"], user["pseudonym"], s["study_id"]))
                out.append({"study_id": s["study_id"], "tasks": s["tasks"], "items": len(mine), "done": done})
        return out

    @router.get("/annotate/next")
    def next_item(study_id: str = Query(...), user: dict[str, Any] = Depends(require("annotator"))) -> dict[str, Any]:
        try:
            item = rs.next_item(ctx, task_specs, study_id, user["pseudonym"], media=media)
        except rs.StudyError as e:
            raise fail(e, 404)
        return item or {"done": True, "study_id": study_id}

    @router.post("/annotate/submit")
    def submit(body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("annotator"))) -> dict[str, Any]:
        try:
            r = rs.submit(ctx, task_specs, str(body["study_id"]), user["pseudonym"], str(body["item_id"]), str(body["action"]),
                          body.get("final_label"), body.get("event_times_ms") or [], int(body.get("replays", 0)),
                          body.get("error_category"), str(body.get("note", ""))[:500], time_range=body.get("time_range"))
        except KeyError as e:
            raise fail(KeyError(f"missing field {e}"))
        except (rs.StudyError, EngineError) as e:
            raise fail(e)
        return {"review_id": r["review_id"], "seconds": r["seconds"], "idle_seconds": r["idle_seconds"]}

    @router.post("/annotate/undo")
    def undo(body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("annotator"))) -> dict[str, Any]:
        r = rs.undo_last(ctx, str(body["study_id"]), user["pseudonym"])
        if r is None:
            raise HTTPException(status_code=409, detail="Nothing to undo in this study.")
        return {"undone": r["review_id"], "item_id": r["item_id"]}

    @router.get("/annotate/media/{item_id}/{index}")
    def media_file(item_id: str, index: int, reveal: bool = False, reason: str = "",
                   user: dict[str, Any] = Depends(require("annotator", "adjudicator"))) -> Response:
        refs = media_refs(ctx, item_id)
        if index < 0 or index >= len(refs):
            raise HTTPException(status_code=404, detail="No such image for this item.")
        img = cv2.imread(str(ctx.store.evidence_path(refs[index])))
        if img is None:
            raise HTTPException(status_code=404, detail="The evidence image is missing from the store.")
        if reveal:
            task = ctx.store.get("annotation_item", item_id)["task"]
            spec = task_specs.get(task)
            if not (spec and spec.raw.get("allow_reveal")):
                raise HTTPException(status_code=403, detail="This task does not allow revealing faces.")
            if len(reason.strip()) < 5:
                raise HTTPException(status_code=400, detail="Give a reason to reveal the face; it is logged.")
            ctx.log.append("annotation.face_revealed", "annotation_engine",
                           {"item_id": item_id, "index": index, "by": user["pseudonym"], "reason": reason[:300]})
        elif ctx.settings.annotation.blur_faces:
            img = blur_heads(img)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @router.get("/annotate/clip/{item_id}/{track}")
    def clip(item_id: str, track: int, user: dict[str, Any] = Depends(require("annotator", "adjudicator"))) -> FileResponse:
        """The original recording around one tracklet, with that person boxed and no identity drawn."""
        from parallax.live.clips import ClipError, make_clip

        item = ctx.store.get("annotation_item", item_id)
        refs = item["unit"]["refs"] if item else []
        if track < 0 or track >= len(refs) or not refs[track].get("tracklet_id"):
            raise HTTPException(status_code=404, detail="No such tracklet for this item.")
        doc = ctx.store.get("tracklet", refs[track]["tracklet_id"])
        if not doc:
            raise HTTPException(status_code=404, detail="The tracklet is missing from the store.")
        try:
            ref = make_clip(ctx, doc["camera_id"], doc["start_ts"] - 1.0, doc["end_ts"] + 1.0, [doc["tracklet_id"]], None, neutral=True)
        except ClipError as e:
            raise HTTPException(status_code=e.status, detail=str(e))
        ctx.log.append("annotation.clip_viewed", "annotation_engine", {"item_id": item_id, "track": track, "by": user["pseudonym"], "ref": ref})
        return FileResponse(ctx.store.evidence_path(ref), media_type="video/webm", headers={"Cache-Control": "no-store"})

    @router.get("/annotate/disagreements")
    def open_disagreements(study_id: str = Query(...), user: dict[str, Any] = Depends(require("adjudicator"))) -> list[dict[str, Any]]:
        from parallax.pipelines.annotation.queue import item_payload

        out = []
        for d in rs.disagreements(ctx, study_id):
            task = ctx.store.get("annotation_item", d["item_id"])["task"]
            spec = task_specs.get(task)
            if spec is None:
                continue
            # Condition A: the adjudicator sees the evidence, not a model's opinion.
            out.append({**d, **{k: v for k, v in item_payload(ctx, spec, d["item_id"], "A", media=media(d["item_id"])).items()
                                if k in ("view", "label_space", "evidence", "scene", "media", "task")}})
        return out

    @router.post("/annotate/adjudicate")
    def adjudicate(body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("adjudicator"))) -> dict[str, Any]:
        try:
            r = rs.adjudicate(ctx, task_specs, str(body["study_id"]), user["pseudonym"], str(body["item_id"]), str(body["final_label"]))
        except (rs.StudyError, EngineError) as e:
            raise fail(e)
        return {"review_id": r["review_id"]}

    @router.get("/annotate/dashboard")
    def dashboard(study_id: str = Query(...), user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        try:
            return rs.dashboard(ctx, study_id)
        except rs.StudyError as e:
            raise fail(e, 404)

    @router.get("/annotate/export")
    def export(study_id: str = Query(...), user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        path = rs.export_csv(ctx, study_id, export_dir)
        return {"file": str(path), "note": "Saved to the work area. It holds no frames and no names."}

    return router


__all__ = ["annotation_router", "session_for"]
