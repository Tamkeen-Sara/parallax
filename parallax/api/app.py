"""HTTP and WebSocket API for the web application (contract in docs/CONTRACTS.md, section 5)."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware

from parallax.core.sitetime import in_zone
from parallax.core.strict import strict_enabled
from parallax.core.context import Context
from parallax.core.schemas import Correction
from parallax.core.store import path_inside
from parallax.live.runtime import Runtime
from parallax.modules.reid.gallery import count_visits

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def result_report(name: str, doc: dict[str, Any]) -> dict[str, Any]:
    """One file of ``results/`` in the shape the web app reads: ``tables`` is always a list.

    Most reports already hold ``tables``; the component table (``components.json``) keeps one table
    as top level ``columns`` and ``rows``, which becomes the only entry of ``tables``. ``notes`` is
    always a list of sentences.
    """
    out = {k: v for k, v in doc.items() if k not in ("columns", "rows")}
    tables = list(doc.get("tables") or [])
    if not tables and isinstance(doc.get("columns"), list) and isinstance(doc.get("rows"), list):
        tables = [{"columns": doc["columns"], "rows": doc["rows"]}]
    notes = doc.get("notes") or []
    return {**out, "file": name, "tables": tables, "notes": [notes] if isinstance(notes, str) else list(notes)}


class _BuiltFiles(StaticFiles):
    """The built scripts and styles. A new build gives them new names, so browsers may keep them."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        r = super().file_response(*args, **kwargs)
        r.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return r


def create_app(ctx: Context, runtime: Optional[Runtime] = None, start_live: bool = True) -> FastAPI:
    app = FastAPI(title="Parallax", version="0.1.0")
    rt = runtime or Runtime(ctx)
    state: dict[str, Any] = {"thread": None, "started": time.time()}

    @app.on_event("startup")
    def _start() -> None:
        if start_live and not rt.running and not rt.finished:
            t = threading.Thread(target=in_zone(ctx.settings.timezone, rt.run), daemon=True, name="live")
            t.start()
            state["thread"] = t

    @app.on_event("shutdown")
    def _stop() -> None:
        rt.stop()

    def audit(kind: str, actor: str, payload: dict[str, Any]) -> None:
        ctx.log.append(kind, actor, payload)

    from parallax.api import auth as auth_mod
    from parallax.api.account_routes import account_router
    from parallax.api.annotation_routes import annotation_router

    app.include_router(account_router(ctx))
    app.include_router(annotation_router(ctx))
    from parallax.api.admin_routes import admin_router

    app.include_router(admin_router(ctx))
    from parallax.api.pipeline_routes import pipeline_router

    app.include_router(pipeline_router(ctx))
    from parallax.api.timetable_routes import load_for, timetable_router

    app.include_router(timetable_router(ctx, lambda: rt.sim_time))
    from parallax.api.alert_routes import alert_router

    def caller(request) -> str:
        """The signed in account, for the log; ``operator`` when the site runs without sign in."""
        if not ctx.settings.auth.required:
            return "operator"
        sess = auth_mod.session_for(ctx, auth_mod.token_from(request.headers.get("authorization"), request.cookies.get(auth_mod.cookie_name(ctx))))
        return sess["pseudonym"] if sess else "operator"

    from parallax.alerts.engine import AlertEngine

    # A runtime always has its engine; a stand-in runtime (tests, tools) gets one of its own. An
    # app built without a site (stream tests) has no alerts.
    if ctx is not None:
        engine = getattr(rt, "alerts", None) or AlertEngine(ctx)

        def take_event(event_id: str, who: str) -> Optional[dict[str, Any]]:
            """Mark an anomaly event as taken by ``who``; None when the site has no such event."""
            doc = ctx.store.get("event", event_id)
            if not doc:
                return None
            taken = {"acked_by": who, "acked_at": time.time()}
            doc["payload"].update(taken)
            ev = rt.anomaly.events.get(event_id) if getattr(rt, "anomaly", None) else None
            if ev is not None:
                ev.payload.update(taken)
            ctx.store.put("event", event_id, doc, camera_id=doc["camera_id"], ts=doc["ts_start"], status=doc["status"])
            audit("alert_acknowledged", who, {"event_id": event_id})
            ctx.bus.publish("event_update", doc)
            return doc

        app.include_router(alert_router(ctx, engine, caller, lambda: getattr(rt, "sim_time", None), take_event))
        from parallax.api.analytics_routes import analytics_router

        app.include_router(analytics_router(ctx))
        from parallax.api.label_routes import label_router

        app.include_router(label_router(ctx))
        from parallax.api.spatial_routes import spatial_router

        app.include_router(spatial_router(ctx))
    timetable, _timetable_error = load_for(ctx)

    @app.middleware("http")
    async def one_site(request, call_next):
        """This application holds one site. A request that names another site is refused, so a
        misrouted request can never be answered with this site's data."""
        wanted = request.query_params.get("site")
        if wanted is not None and wanted != ctx.settings.site:
            return JSONResponse({"detail": f"No site {wanted!r} here; this server holds {ctx.settings.site!r}."}, status_code=404)
        return await call_next(request)

    @app.middleware("http")
    async def require_sign_in(request, call_next):
        """With auth.required, every API path needs a session with a role allowed there."""
        if ctx is None or not ctx.settings.auth.required:
            return await call_next(request)
        roles = auth_mod.allowed_roles(request.url.path, request.method)
        if roles is None:
            return await call_next(request)
        # Prometheus cannot sign in: it scrapes /metrics with the token from PARALLAX_METRICS_TOKEN.
        if request.url.path == "/metrics" and auth_mod.metrics_token_ok(request.headers.get("authorization")):
            return await call_next(request)
        s = auth_mod.session_for(ctx, auth_mod.token_from(request.headers.get("authorization"), request.cookies.get(auth_mod.cookie_name(ctx))))
        if s is None:
            return JSONResponse({"detail": "Sign in first. Your session may have expired."}, status_code=401)
        if not auth_mod.permitted(s["roles"], roles, request.url.path, request.method):
            return JSONResponse({"detail": "Your role on this site does not allow this screen."}, status_code=403)
        return await call_next(request)

    # Health and cameras.
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "site": ctx.settings.site,
            "site_id": ctx.settings.site,
            "data_class": ctx.settings.data_class,
            # Footage times are shown in the site's own zone, not the viewer's (Settings.timezone).
            "timezone": ctx.settings.timezone,
            "cameras": len(rt.cameras),
            "uptime_s": round(time.time() - state["started"], 1),
            "running": rt.running,
            "finished": rt.finished,
            "sim_time": rt.sim_time,
            "agent": [c.name for c in rt.orchestrator.clients],
            "detector": ctx.settings.perception.detector,
            "standins": [s.to_dict() for s in rt.standins],
            "strict_models": strict_enabled(ctx.settings),
            "reid": rt.reid.status(),
        }

    @app.get("/api/cameras")
    def cameras() -> list[dict[str, Any]]:
        out = []
        for c in rt.cameras.values():
            row = {"camera_id": c.camera_id, "name": c.name, "location": c.location, "site": c.site, "fps": rt.metrics["fps"].get(c.camera_id, 0.0), "frames": rt.metrics["frames"].get(c.camera_id, 0), "running": rt.running,
                   "frame_ts": rt.latest_ts.get(c.camera_id), "frame_idx": rt.latest_frame_idx.get(c.camera_id), "mode": rt.mode}
            if timetable is not None:
                # The session label follows the footage clock, so a replay of Monday 9 a.m. shows that class.
                room = timetable.rooms.room_of(c.camera_id)
                slot = timetable.session_for_camera(c.camera_id, rt.sim_time) if room and rt.sim_time else None
                row["room"] = room
                row["room_kind"] = timetable.rooms.room_kind.get(room) if room else None
                row["session"] = slot.to_dict() if slot else None
            out.append(row)
        return out

    @app.get("/api/snapshot/{camera_id}")
    def snapshot(camera_id: str) -> Response:
        jpg = rt.latest_jpeg.get(camera_id)
        if jpg is None:
            if camera_id not in rt.cameras:
                raise HTTPException(404, "unknown camera")
            # A known camera whose first recording has not started yet is not an error: the wall
            # shows "Waiting for footage" and asks again, so it gets an empty answer, not a 404.
            return Response(status_code=204, headers={"Cache-Control": "no-store", "X-Frame-State": "waiting"})
        # The footage time of this frame, from the server's clock, for any client that wants it.
        ts, idx = rt.latest_ts.get(camera_id), rt.latest_frame_idx.get(camera_id)
        headers = {"Cache-Control": "no-store", "X-Frame-Ts": "" if ts is None else f"{ts:.3f}", "X-Frame-Idx": "" if idx is None else str(idx)}
        return Response(jpg, media_type="image/jpeg", headers=headers)

    @app.get("/api/snapshot/{camera_id}/raw")
    def snapshot_raw(camera_id: str) -> Response:
        """The same frame, larger and with no box or label drawn in: one camera's own detail view
        draws those itself, from the ``tracks`` live topic, so they stay legible at any size."""
        jpg = rt.raw_jpeg(camera_id)
        if jpg is None:
            if camera_id not in rt.cameras:
                raise HTTPException(404, "unknown camera")
            return Response(status_code=204, headers={"Cache-Control": "no-store", "X-Frame-State": "waiting"})
        ts, idx = rt.latest_ts.get(camera_id), rt.latest_frame_idx.get(camera_id)
        # Track boxes are in this original frame's own pixel space, which the jpeg above may be
        # downscaled from for bandwidth: a box overlay drawn over it needs these, not the jpeg's
        # own (possibly smaller) pixel size, to land in the right place.
        src = rt.latest_frame.get(camera_id)
        headers = {
            "Cache-Control": "no-store",
            "X-Frame-Ts": "" if ts is None else f"{ts:.3f}",
            "X-Frame-Idx": "" if idx is None else str(idx),
            "X-Frame-Width": "" if src is None else str(src.shape[1]),
            "X-Frame-Height": "" if src is None else str(src.shape[0]),
        }
        return Response(jpg, media_type="image/jpeg", headers=headers)

    @app.get("/api/stream/{camera_id}")
    def stream(camera_id: str) -> StreamingResponse:
        if camera_id not in rt.cameras:
            raise HTTPException(404, "unknown camera")

        # Every pass through the loop lasts about a second at most and ends in a yield, because a
        # worker thread inside this generator cannot see that the browser has gone away until it
        # yields. The stream ends once playback has finished, after sending the final frame.
        def gen():
            last, sent_at, waited = None, 0.0, 0
            while True:
                with rt.frame_cond:
                    rt.frame_cond.wait(timeout=1.0)
                    jpg = rt.latest_jpeg.get(camera_id)
                done = rt.finished or rt.stop_flag.is_set()
                if jpg is None:
                    waited += 1
                    if done or waited > 30:
                        return
                    continue
                now = time.monotonic()
                if jpg is not last or now - sent_at >= 1.0:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
                    last, sent_at = jpg, now
                if done:
                    return

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    # Events and alerts.
    @app.get("/api/events")
    def events(status: Optional[str] = None, camera_id: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        return ctx.store.query("event", status=status, camera_id=camera_id, limit=limit)

    @app.get("/api/events/{event_id}")
    def event(event_id: str) -> dict[str, Any]:
        doc = ctx.store.get("event", event_id)
        if not doc:
            raise HTTPException(404, "unknown event")
        return doc

    @app.post("/api/events/{event_id}/ack")
    def ack(event_id: str, request: Request) -> dict[str, Any]:
        """Take an event. The alerts raised for it are taken by the same person, so the live wall and
        the alert centre never disagree on who is handling it."""
        who = caller(request)
        doc = take_event(event_id, who)
        if doc is None:
            raise HTTPException(404, "unknown event")
        for a in ctx.store.query("alert", status="raised", limit=10_000):
            if a["kind"] == "anomaly" and a["subject"] == event_id:
                engine.transition(a["alert_id"], "acknowledged", who)
        return doc

    # Cases.
    @app.get("/api/cases")
    def cases(limit: int = 100) -> list[dict[str, Any]]:
        return ctx.store.query("case", limit=limit)

    @app.get("/api/cases/{case_id}")
    def case(case_id: str) -> dict[str, Any]:
        doc = ctx.store.get("case", case_id)
        if not doc:
            raise HTTPException(404, "unknown case")
        return {"case": doc, "log": ctx.log.case_records(case_id)["records"]}

    @app.post("/api/cases/{case_id}/correct")
    def correct(case_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        doc = ctx.store.get("case", case_id)
        if not doc:
            raise HTTPException(404, "unknown case")
        corr = Correction(
            correction_id=f"corr-{uuid.uuid4().hex[:10]}",
            target=case_id,
            field="verdict",
            old=doc.get("verdict"),
            new=body.get("verdict"),
            operator=body.get("operator", "operator"),
            ts=time.time(),
            note=body.get("note", ""),
        )
        # The agent's verdict stays in the case and the log; the correction is recorded beside it
        # and becomes a labelled example for the data pipeline.
        doc.setdefault("corrections", []).append(corr.model_dump(mode="json"))
        ctx.store.put("case", case_id, doc, camera_id=doc.get("event_snapshot", {}) and doc["event_snapshot"].get("camera_id"), ts=doc["opened_at"], status=doc.get("verdict"))
        ctx.store.put("correction", corr.correction_id, corr, ts=corr.ts, status="pending_review")
        audit("operator_correction", corr.operator, corr.model_dump(mode="json"))
        ctx.bus.publish("case", doc)
        return corr.model_dump(mode="json")

    @app.get("/api/cases/{case_id}/replay")
    def replay(case_id: str) -> dict[str, Any]:
        from parallax.orchestrator.replay import replay_case

        out = replay_case(ctx, case_id, rt.orchestrator)
        audit("case_replayed", "operator", {"case_id": case_id, "ok": out.get("ok")})
        return out

    @app.post("/api/ask")
    def ask(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        q = (body.get("question") or "").strip()
        if not q:
            raise HTTPException(400, "question is empty")
        c = rt.ask(q)
        return ctx.store.get("case", c.case_id) or c.model_dump(mode="json")

    # People.
    from parallax.analytics import look
    from parallax.analytics import teachers as teacher_links

    @app.get("/api/identities")
    def identities(limit: int = 500) -> list[dict[str, Any]]:
        gap = ctx.settings.analytics.visit_gap_seconds
        docs = [d for d in ctx.store.query("identity", limit=limit, newest_first=False) if not d.get("merged_into")]
        for d in docs:
            d.pop("outfit_vectors", None)
            d.pop("gait_vector", None)
            d["visits"] = count_visits([tuple(iv) for iv in d.get("intervals", [])], gap)
        docs.sort(key=lambda d: int(d["global_id"][1:]) if d["global_id"][1:].isdigit() else 0)
        names = teacher_links.names_by_person(ctx)
        for d in docs:
            if d["global_id"] in names:
                d["name"] = names[d["global_id"]]
        return docs

    # Teacher names linked to person ids (DEC-13). Every review is logged.
    @app.get("/api/teachers/links")
    def teacher_link_list(global_id: Optional[str] = None) -> dict[str, Any]:
        return {"teachers": teacher_links.teacher_names(ctx), "links": teacher_links.links(ctx, global_id, include_rejected=True)}

    @app.post("/api/teachers/links/refresh")
    def teacher_link_refresh() -> dict[str, Any]:
        out = teacher_links.infer_links(ctx)
        audit("teacher_links_refreshed", "operator", out)
        return out

    @app.post("/api/teachers/links/review")
    def teacher_link_review(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return teacher_links.review(ctx, str(body.get("global_id") or ""), str(body.get("name") or ""), str(body.get("status") or ""))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.put("/api/classes/mode")
    def put_class_mode(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Set what a class is running (lecture, closed-book quiz or exam, open-book activity), which
        decides how serious a phone in it is. A person sets it; the footage only suggests it."""
        from parallax.analytics import class_mode

        try:
            return class_mode.set_mode(ctx, str(body.get("room", "")), float(body.get("start", 0)), str(body.get("mode", "")),
                                       caller(request), str(body.get("note", ""))[:300])
        except (class_mode.ModeError, ValueError) as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/identities/{global_id}/look")
    def identity_look(global_id: str) -> dict[str, Any]:
        """Ground truth style attire and the latest behaviour of one person, for the live hover card."""
        d = look.person_look(ctx, global_id)
        if d["seen_at"] is not None:
            d["phone_share_last_hour"] = look.phone_share(ctx, global_id, d["seen_at"] - 3600, d["seen_at"])
        return d

    @app.get("/api/identities/{global_id}")
    def identity(global_id: str) -> dict[str, Any]:
        d = ctx.store.get("identity", global_id)
        if not d:
            raise HTTPException(404, "unknown identity")
        # An id that was merged into another stores where it went, so an operator who still has
        # the old id open (a stale search result, a saved link) lands on the identity it is now
        # part of, not on an empty stub.
        merged_from = None
        chain = {global_id}
        while isinstance(d.get("merged_into"), str) and d["merged_into"] not in chain:
            nxt = ctx.store.get("identity", d["merged_into"])
            if not nxt:
                break
            merged_from, chain = global_id, chain | {d["merged_into"]}
            d = nxt
        if merged_from:
            d = {**d, "merged_from": merged_from}
        d.pop("outfit_vectors", None)
        d.pop("gait_vector", None)
        d["visits"] = count_visits([tuple(iv) for iv in d.get("intervals", [])], ctx.settings.analytics.visit_gap_seconds)
        traj = ctx.store.query("tracklet", global_id=d["global_id"], limit=1000, newest_first=False)
        audit("identity_viewed", "operator", {"global_id": global_id, "resolved_to": d["global_id"] if merged_from else None})
        name_links = teacher_links.links(ctx, d["global_id"])
        if name_links:
            d["name"] = teacher_links.names_by_person(ctx).get(d["global_id"])
        return {"identity": d, "trajectory": traj, "name_links": name_links}

    @app.get("/api/tracklets")
    def tracklets(camera_id: Optional[str] = None, global_id: Optional[str] = None, limit: int = 200) -> list[dict[str, Any]]:
        return ctx.store.query("tracklet", camera_id=camera_id, global_id=global_id, limit=limit)

    @app.post("/api/search")
    def search(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        q = (body.get("query") or "").strip()
        if not q:
            raise HTTPException(400, "query is empty")
        attrs = body.get("attributes") or []
        if not isinstance(attrs, list) or not all(isinstance(x, str) for x in attrs):
            raise HTTPException(400, "attributes must be a list of attribute names")
        out = rt.search.search(q, body.get("camera_id") or None, body.get("ts_from"), body.get("ts_to"), int(body.get("k") or 20), attributes=attrs)
        audit("search", "operator", {"query": q, "results": len(out["results"])})
        return out

    @app.post("/api/search/image")
    def search_image(
        request: Request,
        photo: Optional[UploadFile] = File(default=None),
        tracklet_id: Optional[str] = Form(default=None),
        reason: Optional[str] = Form(default=None),
        ts_from: Optional[float] = Form(default=None),
        ts_to: Optional[float] = Form(default=None),
        camera_ids: Optional[str] = Form(default=None),
        k: Optional[int] = Form(default=None),
        mask_faces: Optional[bool] = Form(default=None),
    ) -> dict[str, Any]:
        """Search by example: an uploaded photo or a stored tracklet, with a reason and a time window."""
        from parallax.modules.search.image_query import ImageSearchError, decode_image, digest

        actor = "operator"
        if ctx.settings.auth.required:
            sess = auth_mod.session_for(ctx, auth_mod.token_from(request.headers.get("authorization"), request.cookies.get(auth_mod.cookie_name(ctx))))
            actor = sess["pseudonym"] if sess else "operator"
        searcher = rt.search.images
        try:
            searcher.validate(reason, ts_from, ts_to)
            if photo is not None and photo.filename:
                limit = int(ctx.settings.search.image_max_upload_mb * 1024 * 1024)
                data = photo.file.read(limit + 1)
                crops, source, source_tracklet, dg = [decode_image(data, limit)], "upload", None, digest(data)
            elif tracklet_id:
                crops, source, source_tracklet, dg = searcher.tracklet_crops(tracklet_id), "tracklet", tracklet_id, None
            else:
                raise ImageSearchError(422, "Upload a photo or give a tracklet id.")
            cams = [c.strip() for c in (camera_ids or "").split(",") if c.strip()]
            return searcher.search(actor, crops, reason, ts_from, ts_to, cams, k, source, source_tracklet, dg, mask=mask_faces)
        except ImageSearchError as e:
            raise HTTPException(e.status, e.message)

    @app.get("/api/activity")
    def activity(camera_id: Optional[str] = None, limit: int = 200) -> list[dict[str, Any]]:
        return ctx.store.query("activity", camera_id=camera_id, limit=limit)

    @app.get("/api/live/playback")
    def live_playback(camera_id: str) -> Any:
        """The newest stored evidence clip of a camera, so a wall with no live feed can still show the footage."""
        folder = Path(ctx.settings.store.evidence_dir) / "clips"
        prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in camera_id) + "_"
        found = sorted(folder.glob(f"{prefix}*.webm"), key=lambda p: p.stat().st_mtime, reverse=True) if folder.is_dir() else []
        if not found:
            if camera_id not in rt.cameras:
                raise HTTPException(404, "unknown camera")
            # A known camera with no stored clip yet is not an error: the wall simply offers no
            # recording, so it gets an empty answer instead of a 404.
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return {"ref": f"clips/{found[0].name}", "url": f"/api/live/playback/file?ref=clips/{found[0].name}"}

    @app.get("/api/live/playback/file")
    def live_playback_file(ref: str) -> FileResponse:
        if not (ref.startswith("clips/") and ref.endswith(".webm") and ".." not in ref):
            raise HTTPException(400, "only stored clips can be played here")
        try:
            p = ctx.store.evidence_path(ref)
        except ValueError:
            raise HTTPException(400, "bad reference")
        if not p.exists():
            raise HTTPException(404, "no such clip")
        return FileResponse(p, media_type="video/webm")

    @app.get("/api/evidence/{ref:path}")
    def evidence(ref: str) -> FileResponse:
        try:
            p = ctx.store.evidence_path(ref)
        except ValueError:
            raise HTTPException(400, "bad reference")
        if not p.exists():
            raise HTTPException(404, "no such evidence")
        audit("footage_viewed", "operator", {"ref": ref})
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/api/clip")
    def clip(ref: Optional[str] = None, event_id: Optional[str] = None, tracklet_id: Optional[str] = None) -> FileResponse:
        from parallax.live.clips import ClipError, make_clip, resolve_window

        try:
            w = resolve_window(ctx, ref=ref, event_id=event_id, tracklet_id=tracklet_id)
            clip_ref = make_clip(ctx, w["camera_id"], w["ts_from"], w["ts_to"], w.get("highlight"), w.get("event"))
        except ClipError as e:
            raise HTTPException(e.status, str(e))
        audit("footage_viewed", "operator", {"ref": clip_ref, "subject": w["subject"], "camera_id": w["camera_id"]})
        return FileResponse(ctx.store.evidence_path(clip_ref), media_type="video/webm", headers={"Cache-Control": "no-store"})

    # Admin.
    @app.get("/api/registry")
    def registry() -> dict[str, Any]:
        return ctx.registry.list()

    @app.get("/api/training/results")
    def training_results() -> dict[str, Any]:
        """What each trained model reported when it was trained, plus result reports.

        Models: every registry version with its own eval.json (the notebook's metrics),
        calibration.json and the training section of its manifest. Reports: every JSON file in
        ``results/`` ({title, module, description, source, tables: [{title, columns, rows}]}), so a
        new notebook's numbers appear by dropping a file there.
        """
        import json as _json

        def read(p: Path) -> Any:
            try:
                return _json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None

        root = Path(ctx.settings.store.artifacts_dir)
        models = []
        for key, entry in ctx.registry.list().items():
            for ver, info in entry.get("versions", {}).items():
                d = root / info.get("path", "")
                man = read(d / "manifest.json") or {}
                tr = man.get("training") or {}
                cal = read(d / "calibration.json") or {}
                models.append({
                    "key": key,
                    "version": ver,
                    "name": info.get("name"),
                    "status": info.get("status"),
                    "production": ver == entry.get("production"),
                    "imported_at": info.get("imported_at"),
                    "framework": info.get("framework"),
                    "note": info.get("note"),
                    "metrics": read(d / "eval.json") or info.get("metrics") or {},
                    "calibration": {k: v for k, v in cal.items() if isinstance(v, (int, float, str, bool))},
                    "training": {
                        "notebook": tr.get("notebook"),
                        "platform": tr.get("platform"),
                        "run_id": tr.get("run_id"),
                        # A bundle's training config is usually a dictionary, but a bundle exported from
                        # another toolchain may keep it as plain text, so only read it when it is a dictionary.
                        "epochs": tr.get("epochs") or (tr["config"].get("epochs") if isinstance(tr.get("config"), dict) else None),
                        "datasets": [ds.get("name") if isinstance(ds, dict) else str(ds) for ds in tr.get("datasets") or []],
                    },
                    "licence": man.get("licence") or {},
                })
        models.sort(key=lambda m: (m["key"], not m["production"], m["version"]), reverse=False)
        reports = []
        results_dir = Path("results")
        for p in sorted(results_dir.glob("*.json")) if results_dir.is_dir() else []:
            doc = read(p)
            if isinstance(doc, dict):
                reports.append(result_report(p.name, doc))
        return {"models": models, "reports": reports}

    @app.get("/api/eval/runs")
    def eval_runs(limit: int = 50) -> list[dict[str, Any]]:
        return ctx.store.query("eval_run", limit=limit)

    @app.get("/api/eval/runs/{run_id}")
    def eval_run(run_id: str) -> dict[str, Any]:
        d = ctx.store.get("eval_run", run_id)
        if not d:
            raise HTTPException(404, "unknown run")
        return d

    # Evaluation and gating from the web application. A run executes in a background thread, one
    # at a time, because retrieval suites load a model and score thousands of images on the same
    # machine that serves the live cameras.
    eval_jobs: dict[str, dict[str, Any]] = {}
    eval_lock = threading.Lock()

    def _start_job(kind: str, label: str, work) -> dict[str, Any]:
        if not eval_lock.acquire(blocking=False):
            running = next((j for j in eval_jobs.values() if j["status"] == "running"), None)
            raise HTTPException(409, f"An evaluation is already running ({running['label'] if running else 'busy'}); wait for it to finish.")
        job = {"job_id": uuid.uuid4().hex[:10], "kind": kind, "label": label, "status": "running", "started": time.time(), "result": None, "error": None}
        eval_jobs[job["job_id"]] = job

        def go() -> None:
            try:
                job["result"] = work()
                job["status"] = "done"
            except Exception as e:  # reported to the operator, and kept in the job record
                job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
            finally:
                job["finished"] = time.time()
                eval_lock.release()

        threading.Thread(target=in_zone(ctx.settings.timezone, go), name=f"eval-{job['job_id']}", daemon=True).start()
        audit(f"{kind}_started", "operator", {"job_id": job["job_id"], "label": label})
        return job

    @app.get("/api/eval/suites")
    def eval_suites() -> list[dict[str, Any]]:
        from parallax.pipelines.evaluation import filter_suites, load_suites

        shown = filter_suites(load_suites(), site=ctx.settings.site)
        return [{k: s.get(k) for k in ("name", "description", "module", "component", "gate", "tags", "sites", "metrics", "pass_marks", "pass_mark_reasons")} for s in shown]

    @app.post("/api/eval/run")
    def eval_start(body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        from parallax.pipelines.evaluation import filter_suites, load_suites, run_suites

        names = list(body.get("suites") or [])
        suites = load_suites()
        suites = filter_suites(suites, names=names, site=ctx.settings.site) if names else filter_suites(suites, site=ctx.settings.site)
        if not suites:
            raise HTTPException(400, "No suite matches.")
        label = ", ".join(s["name"] for s in suites) if names else "all suites"

        def go() -> dict[str, Any]:
            run = run_suites(ctx, suites, trigger="web")
            if ctx.settings.eval_pushgateway_url:
                from parallax.pipelines.evaluation.pushgateway import push_run

                try:
                    push_run(run, ctx.settings.site, ctx.settings.eval_pushgateway_url)
                except RuntimeError as e:
                    # The run itself still succeeded and is stored; only the dashboard push failed.
                    audit("eval_push_failed", "operator", {"run_id": run["run_id"], "error": str(e)})
            return _summary(run)

        return _start_job("eval", label, go)

    @app.post("/api/registry/{module}/{component}/{version}/gate")
    def gate_start(module: str, component: str, version: str) -> dict[str, Any]:
        from parallax.pipelines.evaluation import run_gate

        return _start_job("gate", f"gate {module}/{component} {version}", lambda: run_gate(ctx, module, component, version))

    @app.get("/api/eval/jobs")
    def eval_job_list() -> list[dict[str, Any]]:
        return sorted(eval_jobs.values(), key=lambda j: -j["started"])[:20]

    @app.get("/api/eval/jobs/{job_id}")
    def eval_job(job_id: str) -> dict[str, Any]:
        if job_id not in eval_jobs:
            raise HTTPException(404, "unknown job")
        return eval_jobs[job_id]

    @app.get("/api/analysis/attire")
    def attire_analysis(limit: int = 96) -> dict[str, Any]:
        """The periodic attire analysis reports, newest first. Administrators only (see ROUTE_ROLES).

        The reports hold per stratum rates for evaluation. Nothing here feeds a decision.
        """
        from parallax.pipelines.evaluation.attire import LIMIT_NOTE

        reports = ctx.store.query("analysis_report", status="attire", limit=max(1, min(limit, 500)))
        return {"interval_minutes": ctx.settings.analysis.interval_minutes, "limit_note": LIMIT_NOTE, "reports": reports}

    @app.get("/api/log/verify")
    def log_verify() -> dict[str, Any]:
        return ctx.log.verify()

    @app.get("/api/metrics/live")
    def live_metrics() -> dict[str, Any]:
        return rt.live_metrics()

    @app.get("/metrics")
    def prometheus() -> PlainTextResponse:
        from parallax.api.metrics import site_metrics_text

        return PlainTextResponse(site_metrics_text(ctx, rt), media_type="text/plain; version=0.0.4")

    # WebSocket fan-out of the bus.
    @app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        wanted = sock.query_params.get("site")
        if wanted is not None and wanted != ctx.settings.site:
            await sock.close(code=4404)
            return
        if ctx is not None and ctx.settings.auth.required:
            s = auth_mod.session_for(ctx, sock.query_params.get("token") or sock.cookies.get(auth_mod.cookie_name(ctx)))
            if s is None or not auth_mod.permitted(s["roles"], ("operator",), "/ws", "GET"):
                await sock.close(code=4401)
                return
        await sock.accept()
        q = ctx.bus.subscribe()
        loop = asyncio.get_running_loop()
        try:
            await sock.send_json({"topic": "hello", "data": {"site": ctx.settings.site}})
            while True:
                try:
                    msg = await loop.run_in_executor(None, lambda: q.get(timeout=1.0))
                except queue.Empty:
                    await sock.send_json({"topic": "metrics", "data": _small_metrics(rt)})
                    continue
                await sock.send_json(msg)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            ctx.bus.unsubscribe(q)

    # Web application.
    if FRONTEND_DIST.exists():
        # The built files are text that compresses to about a third, and their names change with
        # their content, so a browser on a slow link downloads each of them once.
        app.mount("/assets", GZipMiddleware(_BuiltFiles(directory=FRONTEND_DIST / "assets")), name="assets")

        @app.get("/{full_path:path}")
        def spa(full_path: str):
            if full_path.startswith(("api/", "ws", "metrics")):
                raise HTTPException(404)
            # The path comes from the request and may hold "..", a drive letter or a backslash, so
            # it is checked first and only a file inside the built web app is ever sent.
            f = path_inside(FRONTEND_DIST, full_path)
            return FileResponse(f if f is not None and f.is_file() else FRONTEND_DIST / "index.html")
    else:

        @app.get("/")
        def root() -> HTMLResponse:
            return HTMLResponse("<p>Parallax API is running. Build the web app with <code>cd frontend && npm install && npm run build</code>.</p>")

    app.state.runtime = rt
    return app


def _summary(run: dict[str, Any]) -> dict[str, Any]:
    """The part of an evaluation run the web application shows; the full run is in the store."""
    return {
        "run_id": run["run_id"],
        "summary": run["summary"],
        "results": [{k: r.get(k) for k in ("suite", "status", "metrics", "reason", "regressions")} for r in run["results"]],
    }


def _small_metrics(rt: Runtime) -> dict[str, Any]:
    m = rt.live_metrics()
    return {k: m[k] for k in ("fps", "tier_counts", "escalation_rate", "latency_ms", "api_cost_usd", "queue", "sim_time", "running", "dropped", "mode")}
