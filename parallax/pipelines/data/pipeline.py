"""The data pipeline: raw footage in, frozen and versioned dataset release out.

Stages run in a fixed order::

    ingest -> gate -> quality -> restore -> segment -> split -> annotate -> release

Each stage writes its result to ``<out_dir>/<dataset name>/stages/<stage>.json`` together with
a fingerprint of its inputs (stage settings, upstream results and, for ingest, the size and
modification time of every source file). When a stage is asked to run again and its
fingerprint has not changed, it is skipped and its saved result is reused, so re-running the
whole pipeline is cheap and never changes a finished release. Running a subset of stages
loads the earlier stages from disk and fails with a clear message if one is missing.

Every stage is logged to the hash-chained event log, refusals are logged one by one, and the
release is stored as a ``dataset_release`` document.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from parallax.core.footage import FootageGuard, FootageWriteRefused
from parallax.pipelines.data.annotate import run_annotate
from parallax.pipelines.data.common import STAGES, DataPipelineError, content_hash, read_json, write_json
from parallax.pipelines.data.consent import run_gate
from parallax.pipelines.data.ingest import ingest_fingerprint_inputs, run_ingest
from parallax.pipelines.data.manifest import Manifest, load_manifest
from parallax.pipelines.data.quality import run_quality
from parallax.pipelines.data.release import run_release
from parallax.pipelines.data.restore import run_restore
from parallax.pipelines.data.segment import run_segment
from parallax.pipelines.data.splits import run_split

PIPELINE_VERSION = "2"  # 2: clips are references with start_s and end_s, not copied files

UPSTREAM: dict[str, list[str]] = {
    "ingest": [],
    "gate": ["ingest"],
    "quality": ["ingest", "gate"],
    "restore": ["ingest", "gate"],
    "segment": ["ingest", "gate", "quality"],
    "split": ["segment"],
    "annotate": ["ingest", "restore", "segment", "split"],
    "release": ["ingest", "gate", "quality", "restore", "segment", "split", "annotate"],
}
OPTIONAL_UPSTREAM = {("segment", "quality"), ("annotate", "restore"), ("release", "quality"), ("release", "restore")}


def _parse_stages(stages: Optional[Iterable[str] | str]) -> list[str]:
    if stages is None:
        return list(STAGES)
    if isinstance(stages, str):
        stages = [s.strip() for s in stages.split(",") if s.strip()]
    stages = list(stages)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise DataPipelineError(f"unknown stage(s) {unknown}; valid stages are {STAGES}")
    return [s for s in STAGES if s in stages]


def _log(ctx: Any, kind: str, payload: dict[str, Any]) -> None:
    if ctx is not None:
        ctx.log.append(kind, "data_pipeline", payload)


def run_data_pipeline(ctx: Any, manifest_path: str | Path, out_dir: str | Path,
                      stages: Optional[Iterable[str] | str] = None, force: bool = False) -> dict[str, Any]:
    """Run the requested stages and return the release dict (or a progress dict without ``release``).

    ``ctx`` is a ``parallax.core.context.Context``; it may be None in scripts that only want
    files on disk, in which case nothing is logged or stored.
    """
    manifest = load_manifest(manifest_path)
    guard = FootageGuard.for_roots([*manifest.footage_roots, *(v.path.parent for v in manifest.videos if v.exists)])
    work = Path(out_dir) / manifest.name
    try:
        guard.check_output(work)
    except FootageWriteRefused as e:
        raise DataPipelineError(str(e)) from e
    work.mkdir(parents=True, exist_ok=True)
    wanted = _parse_stages(stages)
    results: dict[str, dict[str, Any]] = {}
    fingerprints: dict[str, str] = {}
    status: dict[str, str] = {}

    def load_saved(name: str) -> Optional[dict[str, Any]]:
        saved = read_json(work / "stages" / f"{name}.json")
        if saved is not None:
            results[name] = saved["result"]
            fingerprints[name] = saved["fingerprint"]
        return saved

    runners: dict[str, Callable[[], dict[str, Any]]] = {
        "ingest": lambda: run_ingest(manifest, work, ctx),
        "gate": lambda: run_gate(manifest, results["ingest"]),
        "quality": lambda: run_quality(manifest, results["ingest"], results["gate"]),
        "restore": lambda: run_restore(manifest, work, results["ingest"], results["gate"]),
        "segment": lambda: run_segment(manifest, work, results["ingest"], results["gate"], results.get("quality")),
        "split": lambda: run_split(manifest, work, results["segment"]),
        "annotate": lambda: run_annotate(manifest, work, results["ingest"], results.get("restore"), results["segment"], results["split"]),
        "release": lambda: run_release(manifest, work, results),
    }

    for name in STAGES:
        if name not in wanted:
            continue
        for up in UPSTREAM[name]:
            if up in results:
                continue
            if load_saved(up) is None and (name, up) not in OPTIONAL_UPSTREAM:
                raise DataPipelineError(
                    f"stage '{name}' needs the output of '{up}', which has not been run for {work}. "
                    f"Run it first, for example: parallax data run --manifest {manifest.path} --stages {up},{name}"
                )
        extra: Any = None
        if name == "ingest":
            extra = [ingest_fingerprint_inputs(manifest), manifest.purpose, manifest.include_corrections,
                     ctx.store.count("correction") if (ctx is not None and manifest.include_corrections) else 0]
        if name == "gate":
            extra = [manifest.purpose, manifest.holdout_sites]
        if name == "split":
            extra = manifest.holdout_sites
        fp = content_hash({
            "v": PIPELINE_VERSION,
            "stage": name,
            "settings": manifest.stage_settings(name),
            "upstream": {u: fingerprints.get(u) for u in UPSTREAM[name]},
            "extra": extra,
        })
        saved = read_json(work / "stages" / f"{name}.json")
        if not force and name != "release" and saved is not None and saved.get("fingerprint") == fp:
            results[name] = saved["result"]
            fingerprints[name] = fp
            status[name] = "cached"
            _log(ctx, "data.stage", {"dataset": manifest.name, "stage": name, "status": "cached", "fingerprint": fp})
            continue
        t0 = time.time()
        results[name] = runners[name]()
        fingerprints[name] = fp
        write_json(work / "stages" / f"{name}.json", {"stage": name, "fingerprint": fp, "result": results[name]})
        status[name] = "ran"
        counts = results[name].get("counts") if isinstance(results[name].get("counts"), dict) else None
        _log(ctx, "data.stage", {"dataset": manifest.name, "stage": name, "status": "ran", "fingerprint": fp,
                                 "seconds": round(time.time() - t0, 3), "counts": counts})

        if name == "ingest":
            ing = results["ingest"]
            for m in ing["missing"]:
                _log(ctx, "data.source_missing", {"dataset": manifest.name, "pattern": m["pattern"], "reason": m["reason"]})
            # A catalogue of public datasets is still worth releasing (it records terms and
            # refusals), but a footage manifest with no usable file is almost always a wrong path.
            if manifest.videos and ing["counts"]["registered"] == 0 and not manifest.datasets:
                missing = "; ".join(f"{m['pattern']}: {m['reason']}" for m in ing["missing"]) or "every listed file is unreadable or duplicated"
                raise DataPipelineError(f"no usable source footage for '{manifest.name}'. {missing}")
        if name == "gate":
            for d in results["gate"]["videos"] + results["gate"]["datasets"]:
                if d["decision"] == "refused":
                    _log(ctx, "data.consent_refused", {"dataset": manifest.name, "source": d.get("video_id") or d.get("name"),
                                                       "reason": d["reason"]})
        if ctx is not None and name != "release":
            ctx.store.put("dataset_release", f"{manifest.name}@working",
                          {"name": manifest.name, "dir": str(work), "stages": dict(status), "status": "building"},
                          ts=time.time(), status="building")

    out: dict[str, Any] = {"name": manifest.name, "dir": str(work), "stages": status}
    if "release" in results and "release" in wanted:
        rel = results["release"]
        out.update(rel)
        out["stages"] = status
        if ctx is not None:
            ctx.store.put("dataset_release", rel["release_id"], {**rel, "stages": status, "manifest": str(manifest.path)},
                          ts=time.time(), status="released")
            ctx.log.append("data.release", "data_pipeline", {"dataset": manifest.name, "release_id": rel["release_id"],
                                                               "counts": rel["counts"]})
    return out
