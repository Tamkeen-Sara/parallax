"""CVAT integration (plan Task 1.10): Stage 1 tracks go out to CVAT for correction and come back.

Boxes and tracks are corrected in CVAT, not in our review screen. The flow is:

1. ``prepare_clip`` writes a proxy clip into the work area (never the footage root) together with
   the Stage 1 tracks in two CVAT formats, "CVAT for video 1.1" XML and "MOT 1.1". It records the
   Stage 1 tracks in the ``Store`` as ``annot_track`` documents with status ``auto``.
2. ``CvatClient`` creates a task, uploads the proxy and imports the tracks, through the REST API.
   The server address comes from configuration, never from code.
3. A person corrects boxes and tracks in CVAT.
4. ``import_corrected`` exports the task, reads the tracks back and writes them to the ``Store``
   with the ids of what produced them. Track ids survive the round trip: the XML carries each
   track's original id as the attribute ``parallax_track_id``, and the MOT path maps ids back by
   box overlap because CVAT renumbers tracks on MOT import.

Every step appends to the event log. Nothing here writes under a footage root, and the report of
``prepare_clip`` includes a before and after snapshot of every protected root.

Frame numbers: ``TrackRow.frame`` is 1-based, as in MOT. CVAT frames are 0-based. The proxy has
every frame of the clip, so MOT frame ``n`` is proxy frame ``n - 1``.
"""

from __future__ import annotations

import io
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from xml.sax.saxutils import escape

import cv2
import httpx
import numpy as np

from parallax.core.footage import FootageGuard, compare_snapshots, snapshot_tree
from parallax.pipelines.data.annotate import TrackRow, iou_xywh, write_cvat_mot11
from parallax.pipelines.data.clips import materialise
from parallax.pipelines.data.common import sha256_file

ID_ATTRIBUTE = "parallax_track_id"
TRACK_KIND = "annot_track"
TASK_KIND = "annot_task"
CVAT_DIR = "cvat"
XML_FORMAT = "CVAT for video 1.1"
# CVAT names the same file format differently for import and export (checked against v2.82.0).
XML_IMPORT_FORMAT = "CVAT 1.1"
MOT_FORMAT = "MOT 1.1"


class CvatError(RuntimeError):
    pass


@dataclass
class CvatConfigResolved:
    base_url: str
    username: str
    password: str


def resolve_config(settings: Any, env: Optional[dict[str, str]] = None, lab_hosts: tuple[str, ...] | list[str] = ()) -> CvatConfigResolved:
    """Base url from the settings, credentials from the environment. Refuses a non lab host for campus sites."""
    import os

    from parallax.orchestrator.llm import is_lab_url

    env = os.environ if env is None else env
    cfg = settings.annotation.cvat
    if settings.data_class == "campus" and not is_lab_url(cfg.base_url, lab_hosts):
        raise CvatError(f"{cfg.base_url} is not on the lab network and this site holds campus data; campus clips are never sent outside the lab")
    user, pw = env.get("CVAT_USERNAME", ""), env.get("CVAT_PASSWORD", "")
    if not user or not pw:
        raise CvatError("set the CVAT_USERNAME and CVAT_PASSWORD environment variables (the superuser created in docs/CVAT.md)")
    return CvatConfigResolved(cfg.base_url.rstrip("/"), user, pw)


class CvatClient:
    """A small client for the parts of the CVAT REST API this project needs."""

    def __init__(self, base_url: str, username: str, password: str, transport: Optional[httpx.BaseTransport] = None,
                 poll_seconds: float = 2.0, timeout_s: float = 600.0):
        if not base_url:
            raise CvatError("a CVAT base url is required (annotation.cvat.base_url)")
        self.base = base_url.rstrip("/")
        self.http = httpx.Client(base_url=self.base, transport=transport, timeout=120.0, follow_redirects=True)
        self.username, self.password = username, password
        self.poll_seconds, self.timeout_s = poll_seconds, timeout_s
        self._logged_in = False

    def _login(self) -> None:
        if self._logged_in:
            return
        r = self.http.post("/api/auth/login", json={"username": self.username, "password": self.password})
        if r.status_code >= 400:
            raise CvatError(f"CVAT login failed ({r.status_code}): {r.text[:200]}")
        try:
            key = r.json().get("key")
        except ValueError:
            key = None
        if key:
            self.http.headers["Authorization"] = f"Token {key}"
        self._logged_in = True

    def _send(self, method: str, path: str, **kw: Any) -> httpx.Response:
        self._login()
        headers = dict(kw.pop("headers", {}))
        csrf = self.http.cookies.get("csrftoken")
        if csrf and method != "GET":
            headers["X-CSRFTOKEN"] = csrf
        r = self.http.request(method, path, headers=headers, **kw)
        if r.status_code >= 400:
            raise CvatError(f"CVAT {method} {path} failed ({r.status_code}): {r.text[:300]}")
        return r

    def _wait_request(self, rq_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout_s
        while True:
            body = self._send("GET", f"/api/requests/{rq_id}").json()
            state = str(body.get("status", "")).lower()
            if state == "finished":
                return body
            if state == "failed":
                raise CvatError(f"CVAT request {rq_id} failed: {body.get('message')}")
            if time.monotonic() > deadline:
                raise CvatError(f"CVAT request {rq_id} did not finish within {self.timeout_s:.0f} s")
            time.sleep(self.poll_seconds)

    def _finish(self, r: httpx.Response) -> dict[str, Any]:
        if r.status_code == 202:
            rq = r.json().get("rq_id")
            return self._wait_request(rq) if rq else {}
        return {}

    def create_task(self, name: str, label: str = "person") -> int:
        labels = [{"name": label, "attributes": [{"name": ID_ATTRIBUTE, "mutable": True, "input_type": "text", "default_value": "", "values": []}]}]
        r = self._send("POST", "/api/tasks", json={"name": name, "labels": labels})
        return int(r.json()["id"])

    def upload_video(self, task_id: int, path: Path, image_quality: int = 80) -> None:
        with Path(path).open("rb") as f:
            r = self._send("POST", f"/api/tasks/{task_id}/data", data={"image_quality": str(image_quality)}, files={"client_files[0]": (Path(path).name, f, "video/mp4")})
        self._finish(r)

    def import_annotations(self, task_id: int, fmt: str, filename: str, payload: bytes) -> None:
        # No `filename` query parameter: CVAT would then look for a file sent earlier by its resumable upload and
        # answer "No such file were uploaded". The file travels only in the multipart body (found against v2.82.0).
        r = self._send("POST", f"/api/tasks/{task_id}/annotations", params={"format": fmt}, files={"annotation_file": (filename, payload)})
        self._finish(r)

    def export_annotations(self, task_id: int, fmt: str = XML_FORMAT) -> bytes:
        """Export a task's annotations. Returns the raw file (XML text or a zip)."""
        r = self._send("POST", f"/api/tasks/{task_id}/dataset/export", params={"format": fmt, "save_images": "false"})
        done = self._finish(r)
        url = done.get("result_url")
        if not url:
            raise CvatError("CVAT finished the export but gave no result_url")
        got = self.http.get(url if url.startswith("/") else re.sub(r"^https?://[^/]+", "", url))
        if got.status_code >= 400:
            raise CvatError(f"downloading the CVAT export failed ({got.status_code})")
        return got.content

    def task_status(self, task_id: int) -> dict[str, Any]:
        return self._send("GET", f"/api/tasks/{task_id}").json()


def xml_text_from_export(payload: bytes) -> str:
    """CVAT v2.82 returns a "CVAT for video 1.1" export as a zip that holds annotations.xml; older servers and the
    mock return the bare XML. Both are accepted."""
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            names = [n for n in z.namelist() if n.lower().endswith("annotations.xml")]
            if not names:
                raise CvatError(f"the CVAT export zip holds no annotations.xml: {z.namelist()[:5]}")
            return z.read(names[0]).decode("utf-8")
    return payload.decode("utf-8")


def _group(rows: list[TrackRow]) -> dict[int, list[TrackRow]]:
    out: dict[int, list[TrackRow]] = {}
    for r in rows:
        out.setdefault(r.track_id, []).append(r)
    return {k: sorted(v, key=lambda r: r.frame) for k, v in sorted(out.items())}


def build_cvat_xml(rows: list[TrackRow], width: int, height: int, n_frames: int, label: str = "person",
                   task_name: str = "clip", scale: float = 1.0, gap_frames: int = 30) -> str:
    """"CVAT for video 1.1" XML for the tracks. Coordinates are multiplied by ``scale`` (proxy size over source size)."""
    tracks = _group(rows)
    parts = [
        '<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>", "  <meta>", "    <task>",
        f"      <name>{escape(task_name)}</name>", f"      <size>{n_frames}</size>", "      <mode>interpolation</mode>",
        "      <overlap>0</overlap>", "      <flipped>False</flipped>", "      <start_frame>0</start_frame>", f"      <stop_frame>{max(0, n_frames - 1)}</stop_frame>",
        f"      <labels><label><name>{escape(label)}</name><color></color><type>any</type><attributes><attribute><name>{ID_ATTRIBUTE}</name>"
        "<mutable>True</mutable><input_type>text</input_type><default_value></default_value><values></values></attribute></attributes></label></labels>",
        f"      <original_size><width>{width}</width><height>{height}</height></original_size>", "    </task>", "  </meta>",
    ]
    for idx, (tid, tr) in enumerate(tracks.items()):
        parts.append(f'  <track id="{idx}" label="{escape(label)}" source="auto">')
        for i, r in enumerate(tr):
            f = r.frame - 1
            x1, y1, x2, y2 = r.x * scale, r.y * scale, (r.x + r.w) * scale, (r.y + r.h) * scale
            parts.append(f'    <box frame="{f}" outside="0" occluded="0" keyframe="1" xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0">'
                         f'<attribute name="{ID_ATTRIBUTE}">{tid}</attribute></box>')
            nxt = tr[i + 1].frame if i + 1 < len(tr) else None
            if (nxt is None and f + 1 < n_frames) or (nxt is not None and nxt - r.frame > gap_frames):
                parts.append(f'    <box frame="{f + 1}" outside="1" occluded="0" keyframe="1" xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0"></box>')
        parts.append("  </track>")
    parts.append("</annotations>")
    return "\n".join(parts) + "\n"


def parse_cvat_xml(text: str, scale: float = 1.0) -> dict[Any, list[dict[str, Any]]]:
    """Tracks from a "CVAT for video 1.1" export, keyed by the original track id when the attribute is present.

    A track without the attribute (drawn from scratch in CVAT) is keyed ``("new", cvat_track_id)``. Each shape is a dict with
    ``frame`` (1-based), ``x, y, w, h`` in source pixels, ``keyframe`` and ``occluded``. Outside shapes are dropped.
    """
    root = ET.fromstring(text)  # nosec B314: the file comes from our own CVAT server
    out: dict[Any, list[dict[str, Any]]] = {}
    for t in root.iter("track"):
        shapes, pid = [], None
        for b in t.findall("box"):
            for a in b.findall("attribute"):
                if a.get("name") == ID_ATTRIBUTE and (a.text or "").strip():
                    pid = int((a.text or "").strip())
            if b.get("outside") == "1":
                continue
            x1, y1, x2, y2 = (float(b.get(k)) / scale for k in ("xtl", "ytl", "xbr", "ybr"))
            shapes.append({"frame": int(b.get("frame")) + 1, "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1,
                           "keyframe": b.get("keyframe") == "1", "occluded": b.get("occluded") == "1"})
        key: Any = pid if pid is not None else ("new", int(t.get("id")))
        if shapes:
            out.setdefault(key, []).extend(shapes)
    for v in out.values():
        v.sort(key=lambda s: s["frame"])
    return out


def parse_cvat_mot11(payload: bytes, scale: float = 1.0) -> dict[int, list[dict[str, Any]]]:
    """Tracks from a "MOT 1.1" zip, keyed by CVAT's own (renumbered) track id."""
    out: dict[int, list[dict[str, Any]]] = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith("gt/gt.txt") or n == "gt.txt")
        for line in zf.read(name).decode("utf-8").splitlines():
            f = line.strip().split(",")
            if len(f) < 6:
                continue
            out.setdefault(int(f[1]), []).append({"frame": int(f[0]), "x": float(f[2]) / scale, "y": float(f[3]) / scale,
                                                  "w": float(f[4]) / scale, "h": float(f[5]) / scale, "keyframe": True, "occluded": False})
    for v in out.values():
        v.sort(key=lambda s: s["frame"])
    return out


def remap_by_overlap(returned: dict[int, list[dict[str, Any]]], original: dict[int, list[TrackRow]], min_iou: float = 0.5) -> dict[Any, list[dict[str, Any]]]:
    """Map renumbered MOT tracks back to the original ids by mean IoU on shared frames (greedy, best pair first).

    A returned track whose best mean IoU is below ``min_iou`` is new and keyed ``("new", cvat id)``.
    """
    orig_by_frame = {tid: {r.frame: (r.x, r.y, r.w, r.h) for r in rows} for tid, rows in original.items()}
    scores = []
    for cid, shapes in returned.items():
        for tid, fr in orig_by_frame.items():
            vals = [iou_xywh((s["x"], s["y"], s["w"], s["h"]), fr[s["frame"]]) for s in shapes if s["frame"] in fr]
            if vals:
                scores.append((float(np.mean(vals)), cid, tid))
    scores.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_c, used_t, out = set(), set(), {}
    for v, cid, tid in scores:
        if v < min_iou:
            break
        if cid in used_c or tid in used_t:
            continue
        used_c.add(cid)
        used_t.add(tid)
        out[tid] = returned[cid]
    for cid, shapes in returned.items():
        if cid not in used_c:
            out[("new", cid)] = shapes
    return out


def _rows_doc(shapes: list[dict[str, Any]]) -> list[list[Any]]:
    return [[s["frame"], round(s["x"], 1), round(s["y"], 1), round(s["w"], 1), round(s["h"], 1), bool(s["keyframe"]), bool(s["occluded"])] for s in shapes]


def prepare_clip(clip: dict[str, Any], source_path: str | Path, rows: list[TrackRow], work_dir: str | Path, store: Any, log: Any,
                 produced_by: dict[str, Any], guard: Optional[FootageGuard] = None, max_width: int = 640, label: str = "person") -> dict[str, Any]:
    """Write the proxy and the CVAT files for a clip, and record the Stage 1 tracks in the store."""
    guard = guard or FootageGuard.for_roots([Path(source_path).parent])
    work = guard.check_output(work_dir)
    before = {str(r): snapshot_tree(r) for r in guard.roots if r.exists()}
    proxy = materialise(clip, work, source_path, max_width=max_width, guard=guard)
    cap = cv2.VideoCapture(str(proxy))
    pw, ph, n = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    src = cv2.VideoCapture(str(source_path))
    sw = int(src.get(cv2.CAP_PROP_FRAME_WIDTH))
    src.release()
    scale = pw / sw if sw else 1.0
    folder = work / CVAT_DIR / clip["clip_id"]
    folder.mkdir(parents=True, exist_ok=True)
    xml_path = folder / "annotations.xml"
    xml_path.write_text(build_cvat_xml(rows, pw, ph, n, label, clip["clip_id"], scale), encoding="utf-8")
    scaled = [TrackRow(r.frame, r.track_id, r.x * scale, r.y * scale, r.w * scale, r.h * scale, r.conf) for r in rows]
    mot_path = write_cvat_mot11(folder / "annotations_mot11.zip", scaled, label)
    after = {str(r): snapshot_tree(r) for r in guard.roots if r.exists()}
    integrity = {k: compare_snapshots(before[k], after[k]).to_dict() for k in before}
    manifest = {
        "clip_id": clip["clip_id"], "video_id": clip.get("video_id"), "start_frame": clip.get("start_frame"), "end_frame": clip.get("end_frame"),
        "fps": clip.get("fps"), "proxy": str(proxy.relative_to(work)), "proxy_sha256": sha256_file(proxy), "proxy_size": [pw, ph], "proxy_frames": n,
        "scale": scale, "label": label, "xml": str(xml_path.relative_to(work)), "mot11": str(mot_path.relative_to(work)),
        "produced_by": produced_by, "tracks": len({r.track_id for r in rows}), "boxes": len(rows), "footage_integrity": integrity,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    for tid, tr in _group(rows).items():
        store.put(TRACK_KIND, f"{clip['clip_id']}/{tid}", {
            "clip_id": clip["clip_id"], "track_id": tid, "origin": "auto", "rows": [[r.frame, round(r.x, 1), round(r.y, 1), round(r.w, 1), round(r.h, 1), True, False] for r in tr],
            "produced_by": produced_by}, status="auto")
    log.append("cvat_clip_prepared", actor="cvat", payload={k: manifest[k] for k in ("clip_id", "proxy_sha256", "tracks", "boxes", "produced_by")})
    return manifest


def push_clip(client: CvatClient, manifest: dict[str, Any], work_dir: str | Path, store: Any, log: Any, fmt: str = XML_FORMAT) -> int:
    """Create the CVAT task, upload the proxy and import the Stage 1 tracks. Returns the CVAT task id."""
    work = Path(work_dir)
    task_id = client.create_task(manifest["clip_id"], manifest["label"])
    log.append("cvat_task_created", actor="cvat", payload={"clip_id": manifest["clip_id"], "cvat_task_id": task_id, "base_url": client.base})
    client.upload_video(task_id, work / manifest["proxy"])
    log.append("cvat_video_uploaded", actor="cvat", payload={"cvat_task_id": task_id, "proxy_sha256": manifest["proxy_sha256"]})
    if fmt == XML_FORMAT:
        client.import_annotations(task_id, XML_IMPORT_FORMAT, "annotations.xml", (work / manifest["xml"]).read_bytes())
    else:
        client.import_annotations(task_id, MOT_FORMAT, "annotations_mot11.zip", (work / manifest["mot11"]).read_bytes())
    log.append("cvat_tracks_imported_to_cvat", actor="cvat", payload={"cvat_task_id": task_id, "format": fmt, "tracks": manifest["tracks"]})
    store.put(TASK_KIND, manifest["clip_id"], {**{k: manifest[k] for k in ("clip_id", "video_id", "proxy_sha256", "scale", "produced_by")},
                                              "cvat_task_id": task_id, "format": fmt, "base_url": client.base}, status="exported")
    return task_id


def import_corrected(client: CvatClient, clip_id: str, store: Any, log: Any, reviewer: str = "") -> dict[str, Any]:
    """Export the corrected task from CVAT and write the tracks to the store. Returns a summary of what changed."""
    task = store.get(TASK_KIND, clip_id)
    if not task:
        raise CvatError(f"no exported task recorded for clip {clip_id}")
    fmt = task["format"]
    payload = client.export_annotations(task["cvat_task_id"], fmt)
    log.append("cvat_annotations_exported", actor="cvat", payload={"cvat_task_id": task["cvat_task_id"], "format": fmt, "bytes": len(payload)})
    return ingest_export(payload, fmt, clip_id, store, log, reviewer)


def ingest_export(payload: bytes, fmt: str, clip_id: str, store: Any, log: Any, reviewer: str = "") -> dict[str, Any]:
    task = store.get(TASK_KIND, clip_id)
    scale = float(task["scale"])
    originals = {int(d["track_id"]): d for d in (store.get(TRACK_KIND, k) for k in _stored_ids(store, clip_id)) if d}
    if fmt == XML_FORMAT:
        returned = parse_cvat_xml(xml_text_from_export(payload), scale)
    else:
        orig_rows = {tid: [TrackRow(r[0], tid, r[1], r[2], r[3], r[4], 1.0) for r in d["rows"]] for tid, d in originals.items()}
        returned = remap_by_overlap(parse_cvat_mot11(payload, scale), orig_rows)
    produced = {"stage1": task["produced_by"], "cvat_task_id": task["cvat_task_id"], "format": fmt, "reviewer": reviewer or None, "imported_at": time.time()}
    used_ids = set(originals)
    next_id = max(used_ids | {0}) + 1
    kept = corrected = new = removed = 0
    seen: set[int] = set()
    for key, shapes in returned.items():
        if isinstance(key, tuple):
            tid, origin = next_id, "new"
            next_id += 1
            new += 1
        else:
            tid = int(key)
            same = tid in originals and _same_geometry(originals[tid]["rows"], shapes)
            origin = "auto" if same else "corrected"
            kept += same
            corrected += (not same)
        seen.add(tid)
        store.put(TRACK_KIND, f"{clip_id}/{tid}", {"clip_id": clip_id, "track_id": tid, "origin": origin, "rows": _rows_doc(shapes), "produced_by": produced},
                  status="confirmed" if origin == "auto" else origin)
    for tid in sorted(set(originals) - seen):
        removed += 1
        store.put(TRACK_KIND, f"{clip_id}/{tid}", {"clip_id": clip_id, "track_id": tid, "origin": "removed", "rows": [], "produced_by": produced}, status="removed")
    summary = {"clip_id": clip_id, "tracks_unchanged": kept, "tracks_corrected": corrected, "tracks_new": new, "tracks_removed": removed,
               "ids_preserved": sorted(seen & set(originals))}
    store.put(TASK_KIND, clip_id, {**task, "imported_summary": summary}, status="imported")
    log.append("cvat_tracks_imported_to_store", actor="cvat", payload={**summary, "produced_by": produced})
    return summary


def _stored_ids(store: Any, clip_id: str) -> list[str]:
    docs = store.query(TRACK_KIND, limit=100000)
    return sorted({f"{clip_id}/{d['track_id']}" for d in docs if d.get("clip_id") == clip_id})


def _same_geometry(old_rows: list[list[Any]], shapes: list[dict[str, Any]], tol: float = 1.0) -> bool:
    """True when the returned track has exactly the original frames and boxes within ``tol`` pixels.

    Frames CVAT filled in by interpolation between two original rows are ignored, since they are not edits.
    """
    old = {int(r[0]): r[1:5] for r in old_rows}
    new = {s["frame"]: [s["x"], s["y"], s["w"], s["h"]] for s in shapes}
    if set(old) - set(new):
        return False
    if any(f not in old for f, s in ((s["frame"], s) for s in shapes) if s["keyframe"]):
        return False
    return all(max(abs(a - b) for a, b in zip(old[f], new[f])) <= tol for f in old)
