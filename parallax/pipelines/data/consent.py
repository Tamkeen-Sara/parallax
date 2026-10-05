"""Stage 2: consent and licence gate.

Each registered source is either admitted or refused, and every refusal is written down with
its reason. Nothing is dropped silently: the datasheet lists refused and unavailable sources
next to admitted ones, so a reviewer can see exactly what was left out and why.

Rules, applied in order:

1. A source whose consent is ``refused`` is refused.
2. A source without a licence string is refused, because its terms are unknown.
3. A source whose allowed uses do not include the manifest's ``purpose`` is refused.
4. A public dataset that needs a signed agreement, or that is gated (for example a Hugging
   Face dataset whose conditions must be accepted), is refused until ``agreement_on_file`` is
   set to true in the manifest.
5. Missing, unreadable and duplicate files are recorded as ``unavailable``, which is not a
   consent decision but is still reported.
"""

from __future__ import annotations

from typing import Any

from parallax.pipelines.data.manifest import Manifest


def _decide(consent: str, licence: str, allowed: list[str], purpose: str) -> tuple[str, str]:
    if consent == "refused":
        return "refused", "consent refused for this recording"
    if not licence.strip():
        return "refused", "no licence string: the terms of use are unknown"
    if purpose not in allowed:
        return "refused", f"purpose '{purpose}' is not among the allowed uses {sorted(allowed)}"
    return "admitted", "consent and licence permit this purpose"


def run_gate(manifest: Manifest, ingest: dict[str, Any]) -> dict[str, Any]:
    purpose = manifest.purpose
    by_name = {d["name"]: d for d in ingest["datasets"]}
    decisions: list[dict[str, Any]] = []
    for v in ingest["videos"]:
        rec = {"video_id": v["video_id"], "sha256": v["sha256"], "site": v["site"], "camera_id": v["camera_id"]}
        if v["status"] != "registered":
            decisions.append({**rec, "decision": "unavailable", "reason": v.get("reason", v["status"])})
            continue
        decision, reason = _decide(v["consent"], v["licence"], v["allowed_uses"], purpose)
        ds = by_name.get(v.get("dataset") or "")
        if decision == "admitted" and ds is not None and (ds["requires_agreement"] or ds["gated"]) and not ds["agreement_on_file"]:
            decision, reason = "refused", f"dataset {ds['name']} needs an accepted agreement; set agreement_on_file once it is signed"
        decisions.append({**rec, "decision": decision, "reason": reason, "consent": v["consent"], "licence": v["licence"]})
    for m in ingest["missing"]:
        decisions.append(
            {"video_id": None, "pattern": m["pattern"], "site": m["site"], "camera_id": m["camera_id"],
             "decision": "unavailable", "reason": m["reason"]}
        )

    ds_decisions = []
    for d in ingest["datasets"]:
        decision, reason = _decide(d["consent"], d["licence"], d["allowed_uses"], purpose)
        if decision == "admitted" and (d["requires_agreement"] or d["gated"]) and not d["agreement_on_file"]:
            what = "gated access conditions" if d["gated"] else "a signed data agreement"
            decision, reason = "refused", f"needs {what}; set agreement_on_file: true once accepted. {d['access']}".strip()
        ds_decisions.append({"name": d["name"], "decision": decision, "reason": reason, "present": d["present"]})

    admitted = sorted(d["video_id"] for d in decisions if d["decision"] == "admitted")
    return {
        "purpose": purpose,
        "videos": decisions,
        "datasets": ds_decisions,
        "admitted": admitted,
        "counts": {
            "admitted": len(admitted),
            "refused": sum(1 for d in decisions if d["decision"] == "refused"),
            "unavailable": sum(1 for d in decisions if d["decision"] == "unavailable"),
            "datasets_admitted": sum(1 for d in ds_decisions if d["decision"] == "admitted"),
            "datasets_refused": sum(1 for d in ds_decisions if d["decision"] == "refused"),
        },
    }
