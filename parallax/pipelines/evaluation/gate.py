"""The release gate: a candidate bundle reaches production only on evidence.

``run_gate`` runs every gate suite for a ``(module, component)`` key against the candidate
version and decides:

* ``promoted``: every gate suite ran and passed, and no metric regressed beyond tolerance
  against the last recorded run of the current production version.
* ``rejected``: at least one gate suite failed or regressed. The registry marks the
  version rejected, with the reasons.
* ``no_evidence``: no gate suite is defined for the key, or every gate suite was skipped
  because its data or model is missing. The candidate stays staged. A model is never promoted
  just because nothing could test it.
* ``insufficient_evidence``: some gate suites passed but others were skipped. The candidate
  stays staged until every gate suite can run. A suite that passed on precomputed results
  (``details.uses_bundle`` is false) counts as skipped, because it did not run the candidate.
* ``error``: an evaluator crashed. That says nothing about the model, so the candidate stays
  staged and the error is reported.
* ``production_failing``: the version being gated is already in production and now fails.
  It is not demoted automatically, because that would leave the module without a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from parallax.pipelines.evaluation.registry import filter_suites, load_suites
from parallax.pipelines.evaluation.runner import run_suites


def run_gate(ctx: Any, module: str, component: str, version: str,
             suites_dir: Optional[str | Path] = None, suites: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    key = f"{module}/{component}"
    entry = ctx.registry.list().get(key)
    if not entry or version not in entry.get("versions", {}):
        known = sorted((entry or {}).get("versions", {}))
        return {"key": key, "version": version, "status": "unknown_version", "promoted": False,
                "reasons": [f"{key} has no version '{version}' in the registry; known versions: {known or 'none'}. Import it first."]}

    all_suites = suites if suites is not None else load_suites(suites_dir)
    gate_suites = filter_suites(all_suites, module=module, component=component, gate_only=True)
    decision: dict[str, Any] = {"key": key, "version": version, "previous_production": entry.get("production"),
                                "suites": [s["name"] for s in gate_suites]}
    if not gate_suites:
        decision.update(status="no_evidence", promoted=False,
                        reasons=[f"no gate suite is defined for {key}; add one in configs/suites with gate: true"])
        _record(ctx, module, component, version, decision, set_status=False)
        return decision

    run = run_suites(ctx, gate_suites, bundle_overrides={key: version}, trigger=f"gate:{key}@{version}")
    decision["run_id"] = run["run_id"]
    results = run["results"]
    failed = [r for r in results if r["status"] == "fail"]
    regressed = [r for r in results if r.get("regressions")]
    errored = [r for r in results if r["status"] == "error"]
    skipped = [r for r in results if r["status"] == "skipped"]
    # A pass only counts as evidence about the candidate if the evaluator actually ran the
    # candidate bundle. A precomputed scores or results file says nothing about it.
    indirect = [r for r in results if r["status"] == "pass" and (r.get("details") or {}).get("uses_bundle") is False]
    passed = [r for r in results if r["status"] == "pass" and r not in indirect]
    skipped = skipped + indirect

    reasons: list[str] = []
    for r in failed:
        bad = [f"{m} {c['value']} vs {c['mark']}" for m, c in r.get("checks", {}).items() if not c["ok"]]
        reasons.append(f"{r['suite']} failed: {', '.join(bad)}")
    for r in regressed:
        for g in r["regressions"]:
            reasons.append(f"{r['suite']} regressed on {g['metric']}: {g['baseline']} to {g['value']} (tolerance {g['tolerance']})")
    for r in errored:
        reasons.append(f"{r['suite']} errored: {r.get('reason')}")
    for r in skipped:
        if r in indirect:
            reasons.append(f"{r['suite']} passed on precomputed results that did not come from the candidate bundle, so it is not evidence")
        else:
            reasons.append(f"{r['suite']} skipped: {r.get('reason')}")

    if failed or regressed:
        status, promote, reject = "rejected", False, True
    elif errored:
        status, promote, reject = "error", False, False
    elif not passed:
        status, promote, reject = "no_evidence", False, False
    elif skipped:
        status, promote, reject = "insufficient_evidence", False, False
    else:
        status, promote, reject = "promoted", True, False
        reasons.append(f"all {len(passed)} gate suites passed with no regression")
    decision.update(status=status, promoted=promote, reasons=reasons)

    if reject and version == entry.get("production"):
        # Re-gating the live version and finding it failing must not silently demote it, since
        # that would leave no production model. Report it loudly and let a person decide.
        status, reject = "production_failing", False
        reasons.append("this is the current production version; it stays in production until a person replaces it")
        decision.update(status=status, reasons=reasons)

    gate_record = {"status": status, "run_id": run["run_id"], "reasons": reasons}
    if promote:
        ctx.registry.promote(module, component, version, gate=gate_record)
    elif reject:
        ctx.registry.reject(module, component, version, gate=gate_record)
    else:
        _record(ctx, module, component, version, decision, set_status=True)
    ctx.log.append("eval.gate", "evaluation", {k: decision[k] for k in ("key", "version", "status", "promoted", "reasons", "run_id")})
    return decision


def _record(ctx: Any, module: str, component: str, version: str, decision: dict[str, Any], set_status: bool) -> None:
    """Attach the gate outcome to a version that stays staged, without changing production."""
    gate_record = {"status": decision["status"], "run_id": decision.get("run_id"), "reasons": decision["reasons"]}
    current = ctx.registry.list()[f"{module}/{component}"]["versions"][version]["status"]
    if current == "production":
        # Re-gating the live version must not demote it; only record the evidence in the log.
        pass
    else:
        ctx.registry.set_status(module, component, version, current, gate=gate_record)
    if not set_status:
        ctx.log.append("eval.gate", "evaluation", {"key": f"{module}/{component}", "version": version,
                                                   "status": decision["status"], "promoted": False,
                                                   "reasons": decision["reasons"], "run_id": None})
