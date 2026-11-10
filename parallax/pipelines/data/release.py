"""Stage 8: versioned dataset release with a datasheet.

The release id is a content hash. It is computed from everything that defines the dataset:
the manifest name and purpose, the stage settings, every source file hash with its consent
decision, the public dataset fingerprints, the clip definitions (source hash and frame range)
with their split, gold and audit flags, the hash of every MOT annotation file, the proposed
event labels with their current human decisions, and the operator corrections. It excludes
wall-clock times, absolute paths and encoded clip bytes, so the same inputs always give the
same id on any machine, and any change to the inputs gives a new one.

The datasheet follows the sections of "Datasheets for Datasets" (Gebru et al.): motivation,
composition, collection, preprocessing, labelling, uses, distribution and maintenance. It is
written as Markdown for people and JSON for tools.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from parallax.pipelines.data.annotate import DECISIONS_FILE, load_review, review_status_counts
from parallax.pipelines.data.common import content_hash, read_jsonl, write_json


def compute_release_id(manifest, stages: dict[str, dict[str, Any]], review: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    ingest, gate = stages["ingest"], stages["gate"]
    segment, split = stages.get("segment", {}), stages.get("split", {})
    annotate = stages.get("annotate", {})
    quality = stages.get("quality", {})
    decision_by_sha = {d["sha256"]: d["decision"] for d in gate["videos"] if d.get("sha256")}
    basis = {
        "name": manifest.name,
        "purpose": manifest.purpose,
        "holdout_sites": sorted(manifest.holdout_sites),
        "settings": manifest.settings,
        "videos": sorted(
            [v["sha256"], v["site"], v["camera_id"], v["start_time"], decision_by_sha.get(v["sha256"], v["status"])]
            for v in ingest["videos"]
        ),
        "missing": sorted([m["pattern"], m["camera_id"]] for m in ingest["missing"]),
        "datasets": sorted(
            [d["name"], d.get("fingerprint", {}).get("listing_sha256"), g["decision"]]
            for d, g in zip(ingest["datasets"], gate["datasets"])
        ),
        "quality": quality.get("videos", {}),
        "clips": [
            [c["clip_id"], c["source_sha256"], c["start_frame"], c["end_frame"], split.get("assignments", {}).get(c["clip_id"])]
            for c in segment.get("clips", [])
        ],
        "gold_seed": split.get("gold_seed", []),
        "audit_hidden": split.get("audit_hidden", []),
        "annotations": {k: v["mot_sha256"] for k, v in annotate.get("clips", {}).items()},
        "annotator": annotate.get("settings"),
        "proposals": sorted([p["proposal_id"], p["status"], p.get("reviewer")] for p in review),
        "corrections": ingest.get("corrections", {}).get("sha256"),
    }
    return "rel-" + content_hash(basis)[:16], basis


def _summary_quality(quality: dict[str, Any]) -> dict[str, Any]:
    vids = quality.get("videos", {})
    if not vids:
        return {"videos": 0}
    blur = [q["blur"]["laplacian_var_mean"] for q in vids.values() if "blur" in q]
    mean = [q["exposure"]["mean_gray"] for q in vids.values() if "exposure" in q]
    return {
        "videos": len(vids),
        "decoded_frames": sum(q.get("decoded_frames", 0) for q in vids.values()),
        "blur_laplacian_var_mean": round(sum(blur) / len(blur), 3) if blur else None,
        "mean_gray": round(sum(mean) / len(mean), 3) if mean else None,
        "flag_counts": quality.get("flag_counts", {}),
    }


def build_datasheet(manifest, work: Path, stages: dict[str, dict[str, Any]], release_id: str) -> dict[str, Any]:
    ingest, gate = stages["ingest"], stages["gate"]
    segment, split = stages.get("segment", {}), stages.get("split", {})
    annotate, restore = stages.get("annotate", {}), stages.get("restore", {})
    quality = stages.get("quality", {})
    review = load_review(work)
    clips = segment.get("clips", [])
    decisions = {d["video_id"]: d for d in gate["videos"] if d.get("video_id")}
    per_split: dict[str, dict[str, Any]] = {}
    for c in clips:
        s = split.get("assignments", {}).get(c["clip_id"], "unassigned")
        e = per_split.setdefault(s, {"clips": 0, "cameras": set(), "days": set(), "sites": set()})
        e["clips"] += 1
        e["cameras"].add(c["camera_id"])
        e["days"].add(c["day"])
        e["sites"].add(c["site"])
    per_split_json = {k: {"clips": v["clips"], "cameras": sorted(v["cameras"]), "days": sorted(v["days"]), "sites": sorted(v["sites"])}
                      for k, v in sorted(per_split.items())}
    return {
        "release_id": release_id,
        "name": manifest.name,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "manifest": str(manifest.path),
        "motivation": {
            "description": manifest.description,
            "purpose": manifest.purpose,
        },
        "composition": {
            "videos_admitted": len(gate["admitted"]),
            "clips": len(clips),
            "splits": per_split_json,
            "holdout_sites": sorted(manifest.holdout_sites),
            "gold_seed_clips": split.get("gold_seed", []),
            "audit_hidden_count": len(split.get("audit_hidden", [])),
            "public_datasets": [
                {**{k: d[k] for k in ("name", "licence", "access", "url", "modality", "present")},
                 "decision": g["decision"], "reason": g["reason"], "fingerprint": d.get("fingerprint")}
                for d, g in zip(ingest["datasets"], gate["datasets"])
            ],
        },
        "provenance": {
            "videos": [
                {
                    "video_id": v["video_id"],
                    "file_name": v["file_name"],
                    "sha256": v["sha256"],
                    "site": v["site"],
                    "camera_id": v["camera_id"],
                    "start_time": v["start_time"],
                    "consent": v["consent"],
                    "licence": v["licence"],
                    "allowed_uses": v["allowed_uses"],
                    "decision": decisions.get(v["video_id"], {}).get("decision"),
                    "reason": decisions.get(v["video_id"], {}).get("reason"),
                }
                for v in ingest["videos"]
            ],
            "unavailable": [
                {"pattern": m["pattern"], "camera_id": m["camera_id"], "reason": m["reason"]} for m in ingest["missing"]
            ],
            "clips": [
                {**{k: c[k] for k in ("clip_id", "video_id", "source_sha256", "start_frame", "end_frame", "day", "file", "file_sha256")},
                 "split": split.get("assignments", {}).get(c["clip_id"])}
                for c in clips
            ],
            "restored_copies": {k: v for k, v in restore.get("videos", {}).items() if v.get("path")},
            "corrections": ingest.get("corrections", {}),
        },
        "consent_gate": {"purpose": gate["purpose"], "counts": gate["counts"]},
        "quality_summary": _summary_quality(quality),
        "preprocessing": {
            "restoration": restore.get("settings", {"method": "none"}),
            "segmentation": segment.get("settings", {}),
        },
        "labelling": {
            "annotator": annotate.get("settings"),
            "perception_files": len(annotate.get("clips", {})),
            "perception_status": "auto_proposed: boxes and identities must be corrected in CVAT before use as ground truth",
            "event_status_counts": review_status_counts(work) if review else {"proposed": 0, "accepted": 0, "edited": 0, "rejected": 0},
            "decisions_logged": len(read_jsonl(work / DECISIONS_FILE)),
        },
        "uses": {
            "allowed": sorted({u for v in ingest["videos"] for u in v["allowed_uses"]}),
            "not_allowed": [
                "identifying or profiling individuals outside the approved study",
                "emotion inference from faces or bodies, which the EU AI Act prohibits in education settings",
                "training on the holdout site or tuning on the hidden audit set",
            ],
        },
        "distribution": {"default_visibility": "private", "note": "Push to Kaggle as a private dataset unless every source allows public release."},
        "maintenance": {"rerun": f"parallax data run --manifest {manifest.path}", "release_id_rule": "content hash of sources, decisions, clip definitions and labels"},
    }


def datasheet_markdown(ds: dict[str, Any]) -> str:
    c, p = ds["composition"], ds["provenance"]
    lines = [
        f"# Datasheet: {ds['name']}",
        "",
        f"Release id: `{ds['release_id']}`",
        "",
        f"Created: {ds['created_at']}",
        "",
        "## Motivation",
        "",
        ds["motivation"]["description"] or "No description given in the manifest.",
        "",
        f"Declared purpose: {ds['motivation']['purpose']}.",
        "",
        "## Composition",
        "",
        f"The release holds {c['clips']} clips from {c['videos_admitted']} admitted videos. Splits are assigned by site, camera and day, never by frame.",
        "",
        "| Split | Clips | Sites | Cameras | Days |",
        "|---|---|---|---|---|",
    ]
    for name, s in c["splits"].items():
        lines.append(f"| {name} | {s['clips']} | {', '.join(s['sites'])} | {', '.join(s['cameras'])} | {', '.join(s['days'])} |")
    lines += [
        "",
        f"Holdout sites: {', '.join(c['holdout_sites']) or 'none'}. Gold seed clips: {len(c['gold_seed_clips'])}. Hidden audit clips: {c['audit_hidden_count']} (listed separately, not shared with annotators).",
        "",
    ]
    if c["public_datasets"]:
        lines += ["### Public datasets", "", "| Dataset | Licence | Present | Decision | Reason |", "|---|---|---|---|---|"]
        for d in c["public_datasets"]:
            lines.append(f"| {d['name']} | {d['licence']} | {'yes' if d['present'] else 'no'} | {d['decision']} | {d['reason']} |")
        lines.append("")
    lines += ["## Provenance and consent", "", "| Video | SHA-256 (first 16) | Site | Camera | Start | Consent | Decision | Reason |", "|---|---|---|---|---|---|---|---|"]
    for v in p["videos"]:
        lines.append(
            f"| {v['video_id']} | {v['sha256'][:16]} | {v['site']} | {v['camera_id']} | {v['start_time'] or 'unknown'} | {v['consent']} | {v['decision']} | {v['reason']} |"
        )
    if p["unavailable"]:
        lines += ["", "Sources named in the manifest but not available:", ""]
        for m in p["unavailable"]:
            lines.append(f"- `{m['pattern']}` ({m['camera_id'] or 'camera from file name'}): {m['reason']}")
    q = ds["quality_summary"]
    lines += [
        "",
        "## Quality",
        "",
        "Scores only. No footage was removed or altered because of them.",
        "",
        f"- Videos assessed: {q.get('videos', 0)}, decoded frames: {q.get('decoded_frames', 0)}",
        f"- Mean variance of Laplacian: {q.get('blur_laplacian_var_mean')}",
        f"- Mean grey level: {q.get('mean_gray')}",
        f"- Flags: {q.get('flag_counts') or 'none'}",
        "",
        "## Preprocessing",
        "",
        f"- Restoration: {ds['preprocessing']['restoration']}. Enhanced copies are labelled and never replace originals.",
        f"- Segmentation: {ds['preprocessing']['segmentation']}",
        "",
        "## Labelling",
        "",
        f"- Perception annotator: {ds['labelling']['annotator']}",
        f"- Perception status: {ds['labelling']['perception_status']}",
        f"- Event labels: {ds['labelling']['event_status_counts']}. Only accepted and edited proposals are labels.",
        f"- Human decisions logged: {ds['labelling']['decisions_logged']}",
        "",
        "## Uses",
        "",
        f"Allowed: {', '.join(ds['uses']['allowed']) or 'none declared'}.",
        "",
        "Not allowed:",
        "",
    ]
    lines += [f"- {u}" for u in ds["uses"]["not_allowed"]]
    lines += [
        "",
        "## Distribution",
        "",
        ds["distribution"]["note"],
        "",
        "## Maintenance",
        "",
        f"Rebuild with `{ds['maintenance']['rerun']}`. The release id is a {ds['maintenance']['release_id_rule']}.",
        "",
    ]
    return "\n".join(lines)


def run_release(manifest, work: Path, stages: dict[str, dict[str, Any]]) -> dict[str, Any]:
    review = load_review(work)
    release_id, basis = compute_release_id(manifest, stages, review)
    ds = build_datasheet(manifest, work, stages, release_id)
    write_json(work / "datasheet.json", ds)
    (work / "datasheet.md").write_text(datasheet_markdown(ds))
    write_json(work / "release_basis.json", basis)
    release = {
        "release_id": release_id,
        "name": manifest.name,
        "purpose": manifest.purpose,
        "dir": str(work),
        "datasheet": "datasheet.md",
        "counts": {
            "admitted": stages["gate"]["counts"]["admitted"],
            "refused": stages["gate"]["counts"]["refused"],
            "unavailable": stages["gate"]["counts"]["unavailable"],
            "clips": len(stages.get("segment", {}).get("clips", [])),
            "splits": stages.get("split", {}).get("counts", {}),
            "proposals": ds["labelling"]["event_status_counts"],
        },
        # Redistribution is a use like any other: research licences such as those of Avenue or
        # Market-1501 do not allow re-hosting, so every admitted source must list public_release.
        "allows_public_release": bool(ingest_admitted(stages)) and all(
            "public_release" in v["allowed_uses"] for v in ingest_admitted(stages)
        ),
    }
    write_json(work / "release.json", release)
    return release


def ingest_admitted(stages: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    admitted = set(stages["gate"]["admitted"])
    return [v for v in stages["ingest"]["videos"] if v.get("video_id") in admitted]
