"""Stage 1: ingest and register.

Every source file is registered with its site, camera, start time and SHA-256 hash before
anything else touches it. A file that the manifest names but that is not on disk is recorded
with status ``missing`` and a clear reason, so a release can never quietly lose a camera.
Public datasets are registered by a fingerprint of their file listing (relative path and size),
which is cheap to compute and still changes if any file is added, removed or resized.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Optional

from parallax.pipelines.data.common import content_hash, sha256_file, write_jsonl
from parallax.pipelines.data.manifest import Manifest
from parallax.pipelines.data.video import probe


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.]+", "_", text).strip("_") or "x"


def make_video_id(site: str, camera_id: str, sha: str) -> str:
    return f"{_slug(site)}-{_slug(camera_id)}-{sha[:10]}"


def dataset_fingerprint(root: Path, max_files: int = 2_000_000) -> dict[str, Any]:
    entries = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            p = Path(dirpath) / fn
            try:
                entries.append((str(p.relative_to(root)), p.stat().st_size))
            except OSError:
                continue
            if len(entries) >= max_files:
                break
    entries.sort()
    return {"n_files": len(entries), "bytes": sum(s for _, s in entries), "listing_sha256": content_hash(entries)}


def ingest_fingerprint_inputs(manifest: Manifest) -> list[Any]:
    """Cheap identity of the inputs (path, size, mtime) used to decide whether ingest can be skipped."""
    out: list[Any] = []
    for v in manifest.videos:
        if v.exists:
            st = v.path.stat()
            out.append([str(v.path.resolve()), st.st_size, int(st.st_mtime)])
        else:
            out.append([v.pattern, None, None])
    for d in manifest.datasets:
        out.append([d.name, str(d.root) if d.root else None, d.exists])
    return out


def run_ingest(manifest: Manifest, work: Path, ctx: Optional[Any] = None) -> dict[str, Any]:
    videos: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    for v in manifest.videos:
        base = {
            "pattern": v.pattern,
            "site": v.site,
            "camera_id": v.camera_id,
            "start_time": v.start_time.isoformat() if v.start_time else None,
            "consent": v.consent,
            "licence": v.licence,
            "allowed_uses": sorted(v.allowed_uses),
            "source_type": v.source_type,
            "dataset": v.dataset,
            "notes": v.notes,
        }
        if not v.exists:
            ds = next((d for d in manifest.datasets if d.name == v.dataset), None)
            action = f"Run {ds.fetch}" if ds is not None and ds.fetch else "Generate or copy the footage there"
            if "{" in base["camera_id"]:
                base["camera_id"] = ""
            rec = {
                **base,
                "status": "missing",
                "reason": f"no file matches '{v.pattern}'. {action}, or fix the path in {manifest.path}.",
            }
            missing.append(rec)
            continue
        sha = sha256_file(v.path)
        meta = probe(v.path)
        vid = make_video_id(v.site, v.camera_id, sha)
        rec = {
            **base,
            "video_id": vid,
            "file_name": v.path.name,
            "path": str(v.path.resolve()),
            "sha256": sha,
            "bytes": v.path.stat().st_size,
            "probe": meta,
            "status": "registered" if meta.get("readable") else "unreadable",
        }
        if not meta.get("readable"):
            rec["reason"] = "OpenCV could not decode the file. Check the codec or re-mux it with ffmpeg."
        if sha in seen_hashes:
            rec["status"] = "duplicate"
            rec["reason"] = f"identical bytes to {seen_hashes[sha]}"
        else:
            seen_hashes[sha] = vid
        videos.append(rec)
    videos.sort(key=lambda r: (r["video_id"], r["pattern"]))

    datasets = []
    for d in manifest.datasets:
        rec = {
            "name": d.name,
            "root": d.root_pattern,
            "consent": d.consent,
            "licence": d.licence,
            "allowed_uses": sorted(d.allowed_uses),
            "access": d.access,
            "requires_agreement": d.requires_agreement,
            "agreement_on_file": d.agreement_on_file,
            "gated": d.gated,
            "url": d.url,
            "modality": d.modality,
            "used_by": d.used_by,
            "fetch": d.fetch,
            "present": d.exists,
        }
        if d.exists:
            rec["fingerprint"] = dataset_fingerprint(d.root)
        else:
            hint = f" Run {d.fetch}." if d.fetch else ""
            rec["reason"] = f"not downloaded: {d.root_pattern} does not exist.{hint}"
        datasets.append(rec)
    datasets.sort(key=lambda r: r["name"])

    corrections: dict[str, Any] = {"included": False}
    if manifest.include_corrections and ctx is not None:
        rows = ctx.store.query("correction", limit=1_000_000, newest_first=False)
        rows.sort(key=lambda r: str(r.get("correction_id", "")))
        p = write_jsonl(work / "sources" / "corrections.jsonl", rows)
        corrections = {"included": True, "count": len(rows), "file": str(p.relative_to(work)), "sha256": sha256_file(p)}

    return {
        "videos": videos,
        "missing": missing,
        "datasets": datasets,
        "corrections": corrections,
        "counts": {
            "registered": sum(1 for r in videos if r["status"] == "registered"),
            "missing": len(missing),
            "unreadable": sum(1 for r in videos if r["status"] == "unreadable"),
            "duplicate": sum(1 for r in videos if r["status"] == "duplicate"),
            "datasets": len(datasets),
            "datasets_present": sum(1 for r in datasets if r["present"]),
        },
    }
