"""Label area endpoints (Phase A P4): frozen label releases and the quality of the annotation pipeline.

``GET /api/label/releases`` lists the dataset releases of the site (store kind ``dataset_release``,
written by ``parallax data run``), newest first, each with its counts, whether its sources allow a
public release, and the registered models whose training datasets name the release, by its id or
its dataset name. A release still being built (id ``<name>@working``) is listed as in progress.
``GET /api/label/releases/{release_id}`` adds the datasheet the release wrote beside its files.

``GET /api/label/quality`` returns the annotation engine measurements of ``results/annotation_engine.json``
(proposer and judge accuracy per label type against public truth, the judges and whether they may
auto accept, and the findings of the refinement loop), plus whether the retraining loop has run.

Site administrators and administrators only: releases name datasets and their licences.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException

from parallax.core.context import Context

ENGINE_RESULTS = Path("results") / "annotation_engine.json"


def _read(p: Path) -> Optional[Any]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _models(ctx: Context) -> list[dict[str, Any]]:
    """Every registered model version with the dataset names its manifest says it was trained on."""
    root = Path(ctx.settings.store.artifacts_dir)
    out = []
    for key, entry in ctx.registry.list().items():
        for ver, info in entry.get("versions", {}).items():
            man = _read(root / info.get("path", "") / "manifest.json") or {}
            tr = man.get("training") or {}
            names = set()
            for ds in tr.get("datasets") or []:
                if isinstance(ds, dict):
                    names.update(str(ds[k]) for k in ("name", "release_id", "release") if ds.get(k))
                else:
                    names.add(str(ds))
            if tr.get("release_id"):
                names.add(str(tr["release_id"]))
            out.append({"key": key, "version": ver, "name": info.get("name"), "production": ver == entry.get("production"), "datasets": names})
    return out


def _summary(doc: dict[str, Any], models: list[dict[str, Any]]) -> dict[str, Any]:
    rid, name = doc.get("release_id", ""), doc.get("name", "")
    working = rid.endswith("@working")
    trained = [{k: m[k] for k in ("key", "version", "name", "production")} for m in models if rid in m["datasets"] or (name and name in m["datasets"])]
    return {"release_id": rid, "name": name, "purpose": doc.get("purpose", ""), "working": working, "counts": doc.get("counts") or {},
            "allows_public_release": doc.get("allows_public_release"), "manifest": doc.get("manifest"), "dir": doc.get("dir"),
            "stages": sorted((doc.get("stages") or {}).keys()) if isinstance(doc.get("stages"), dict) else [], "models": trained,
            "models_note": None if trained else "No registered model names this release or its dataset among its training data"}


def label_router(ctx: Context) -> APIRouter:
    r = APIRouter(prefix="/api/label", tags=["label"])

    @r.get("/releases")
    def releases() -> dict[str, Any]:
        models = _models(ctx)
        docs = ctx.store.query("dataset_release", limit=1000)
        return {"releases": [_summary(d, models) for d in docs]}

    @r.get("/releases/{release_id}")
    def release(release_id: str) -> dict[str, Any]:
        doc = ctx.store.get("dataset_release", release_id)
        if doc is None:
            raise HTTPException(404, "unknown release")
        sheet = _read(Path(doc["dir"]) / "datasheet.json") if doc.get("dir") else None
        return {**_summary(doc, _models(ctx)), "datasheet": sheet}

    @r.get("/quality")
    def quality() -> dict[str, Any]:
        doc = _read(ENGINE_RESULTS)
        retrain = ctx.store.query("retraining_loop", limit=20)
        return {
            "file": ENGINE_RESULTS.as_posix(),
            "engine": doc,
            "engine_note": None if doc else "No annotation engine measurements yet; run the proposer and judge evaluation to write them",
            "retraining": retrain,
            "retraining_note": None if retrain else (
                "The retraining loop has not run on this site yet: proposals, a reviewed sample, a release, one model retrained "
                "on it and the measured gain (Phase A P4)"),
        }

    return r
