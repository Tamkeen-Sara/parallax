"""Evaluation of the companion prior (Task 2.11) on the synthetic seven day scenario.

The scenario (``parallax.demo.synthetic.generate_companion``) is rendered once. The live pipeline then
runs over it twice with identical settings, once with the prior off and once with it on. Day 7 holds
the cases the prior is for: a companion who cannot be recognised on their own, and the cases it must
not help: a stranger who is hard to recognise but walks alone, and a newcomer.

Everything here is synthetic. The numbers prove that the mechanism works and that its guard holds,
they are not research results, and the report says so.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from parallax.core.config import Settings
from parallax.core.context import Context
from parallax.core.schemas import Camera
from parallax.core.sitetime import local
from parallax.pipelines.evaluation.runner import SkipSuite


def scenario_settings(footage: Path, work: Path, prior: bool, overrides: Optional[dict[str, Any]] = None) -> Settings:
    index = json.loads((footage / "index.json").read_text())
    cams = [
        Camera(camera_id=m["camera_id"], name=m["camera_id"], location="synthetic", site="demo-companion", source=m["source"])
        for m in index
    ]
    s = Settings(
        # strict_enabled() (parallax.core.strict) exempts a site only when its name starts with
        # "demo"; this scenario intentionally uses several stand-ins (ground truth boxes and
        # keypoints, the auto appearance embedder, sqlite), so it must be named to match that
        # convention or every run errors with StrictModelsError, no matter which real site asked
        # for the companion-prior gate.
        site="demo-companion-synthetic",
        data_class="public",
        cameras=cams,
        store={"url": f"sqlite:///{(work / 'p.db').as_posix()}", "evidence_dir": str(work / "evidence"), "eventlog_path": str(work / "log.jsonl"), "artifacts_dir": str(work / "artifacts")},
        perception={"detector": "sidecar", "pose": "sidecar", "tracker": "bytetrack", "sample_fps": 10, "min_person_height": 40, "track_lost_seconds": 1.5},
        reid={"embedder": "auto", "companion_prior": prior, **(overrides or {})},
        live={"realtime": False},
    )
    return s


def run_scenario(footage: Path, work: Path, prior: bool, overrides: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Run the live pipeline on the scenario footage and return the stored tracklets and log summary."""
    from parallax.live.runtime import Runtime

    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    ctx = Context.from_settings(scenario_settings(footage, work, prior, overrides))
    rt = Runtime(ctx)
    rt.run()
    rows = ctx.store.query("tracklet", limit=100000, newest_first=False)
    log_supported = [r for r in ctx.log.records() if r.get("kind") == "reid_verdict" and r.get("payload", {}).get("companion_supported")]
    out = {"tracklets": rows, "identities": len([d for d in ctx.store.query("identity") if not d.get("merged_into")]), "companion_log": log_supported, "edges": ctx.store.query("companion_edge")}
    ctx.store.engine.dispose()
    return out


def _day(ts: float) -> str:
    return local(ts).strftime("%Y-%m-%d")


def gid_to_person(rows: list[dict[str, Any]]) -> dict[str, str]:
    """The person each global id stands for, by majority of the ground truth of its tracklets."""
    votes: dict[str, Counter] = {}
    for r in rows:
        if r.get("global_id") and r.get("gt_identity"):
            votes.setdefault(r["global_id"], Counter())[r["gt_identity"]] += 1
    return {g: c.most_common(1)[0][0] for g, c in votes.items()}


def wrong_id_rate(rows: list[dict[str, Any]], only: Optional[set[str]] = None) -> tuple[float, int, int]:
    """Share of known verdicts whose id stands for somebody else, with the counts."""
    who = gid_to_person(rows)
    known = [r for r in rows if r.get("verdict") == "known" and r.get("gt_identity") and (only is None or r["tracklet_id"] in only)]
    wrong = sum(1 for r in known if who.get(r["global_id"]) != r["gt_identity"])
    return (wrong / len(known) if known else 0.0), wrong, len(known)


def score(off: dict[str, Any], on: dict[str, Any], test_day: str) -> dict[str, Any]:
    """Compare the prior on and off. Targets are the test day tracklets that were ambiguous with the prior off."""
    off_rows = {r["tracklet_id"]: r for r in off["tracklets"]}
    on_rows = {r["tracklet_id"]: r for r in on["tracklets"]}
    shared = sorted(set(off_rows) & set(on_rows))
    who_on = gid_to_person(on["tracklets"])
    targets = [t for t in shared if _day(off_rows[t]["start_ts"]) == test_day and off_rows[t].get("verdict") == "ambiguous" and off_rows[t].get("gt_identity")]
    converted = [t for t in targets if on_rows[t].get("verdict") == "known"]
    recovered = [t for t in converted if who_on.get(on_rows[t]["global_id"]) == on_rows[t]["gt_identity"]]
    wrong_converted = [t for t in converted if t not in recovered]
    rate_off, wrong_off, known_off = wrong_id_rate(off["tracklets"])
    rate_on, wrong_on, known_on = wrong_id_rate(on["tracklets"])
    supported = [r for r in on["tracklets"] if r.get("attributes", {}).get("identity", {}).get("companion_supported")]
    unsupported_claims = [r["tracklet_id"] for r in supported if r.get("verdict") != "known"]
    return {
        "metrics": {
            "ambiguous_tracklets_prior_off": len(targets),
            "identities_recovered": len(recovered),
            "abstentions_converted": len(converted),
            "wrong_conversions": len(wrong_converted),
            "wrong_id_rate_off": rate_off,
            "wrong_id_rate_on": rate_on,
            "wrong_id_rate_increase": rate_on - rate_off,
            "identities_created_increase": on["identities"] - off["identities"],
            "companion_supported_verdicts": len(supported),
        },
        "details": {
            "synthetic": True,
            "note": "Synthetic seven day scenario. These numbers show the mechanism and its guard, and are not research results.",
            "test_day": test_day,
            "targets": targets,
            "recovered": recovered,
            "wrong_conversions": wrong_converted,
            "known_off": known_off,
            "known_on": known_on,
            "wrong_off": wrong_off,
            "wrong_on": wrong_on,
            "unsupported_marks": unsupported_claims,
            "edges_stored": len(on["edges"]),
            "log_records_with_anchor": len(on["companion_log"]),
        },
    }


def companion_prior(ctx: Any, suite: dict[str, Any], bundle_dir: Optional[Path]) -> dict[str, Any]:
    """Suite evaluator: render the synthetic scenario, run it with the prior off and on, and score both.

    ``data.strengths`` lists how heavily the companion is hidden on the test day (the share of the body
    behind the cart). The first entry gives the reported metrics. Every entry appears under ``details.sweep``,
    because the prior can only help a tracklet that is already close to a match, so the answer depends on
    how hidden the companion is.
    """
    data = suite.get("data", {})
    from parallax.demo.synthetic import COMPANION_DAYS, generate_companion

    root = Path(data.get("work_dir", "runs/eval/companion_prior"))
    strengths = [float(x) for x in data.get("strengths", [data.get("strength", 0.5)])]
    results = []
    for strength in strengths:
        footage = root / f"videos_{strength:.2f}"
        if not (footage / "index.json").exists():
            generate_companion(footage, seed=int(data.get("seed", 11)), degrade=str(data.get("degrade", "occlusion")), strength=strength)
        index = json.loads((footage / "index.json").read_text())
        if len(index) < COMPANION_DAYS:
            raise SkipSuite("the companion footage is incomplete")
        first = min(dt.datetime.fromisoformat(m["start_time"]) for m in index)
        test_day = (first + dt.timedelta(days=COMPANION_DAYS - 1)).strftime("%Y-%m-%d")
        off = run_scenario(footage, root / f"off_{strength:.2f}", False, data.get("reid"))
        on = run_scenario(footage, root / f"on_{strength:.2f}", True, data.get("reid"))
        results.append((strength, score(off, on, test_day)))
    primary = results[0][1]
    keys = ("ambiguous_tracklets_prior_off", "identities_recovered", "abstentions_converted", "wrong_conversions", "wrong_id_rate_off", "wrong_id_rate_on")
    primary["details"]["sweep"] = [{"strength": st, **{k: r["metrics"][k] for k in keys}} for st, r in results]
    primary["details"]["strength"] = results[0][0]
    return primary
