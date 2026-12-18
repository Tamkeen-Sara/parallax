"""Split identities whose stored tracklets already violate the site's own transit floor (D-15).

The live and offline assignment paths both gate new matches on ``Gallery.feasible``, but neither
one revisits a tracklet once it has already been given a global id. An identity built before the
transit floor existed, or built by a path that somehow missed it, can therefore still carry a move
between two cameras faster than the site's own floor allows. This script finds those moves from
tracklet fields only (camera ids, timestamps, global ids; never a frame, a crop or a description)
and demotes the smaller side of the split back to ambiguous, so a later consolidation pass can
decide it properly instead of leaving a known trajectory that is physically impossible.

It never guesses a new identity for the demoted tracklets and never recomputes outfit, gait or
face profiles, since that needs the real embeddings; the kept identity's sightings, cameras, days
and seen window are recomputed from its own surviving tracklets, which is exact and needs nothing
but fields already on each tracklet.

Dry run by default; pass --apply to write. Prints aggregate counts only.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy import select

from parallax.core.config import load_settings
from parallax.core.context import Context
from parallax.core.store import docs
from parallax.modules.reid.gallery import _day
from parallax.spatial.transitions import TransitPrior


def _infeasible(transit: TransitPrior, a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["camera_id"] == b["camera_id"]:
        return False
    if a["start_ts"] >= b["end_ts"] and transit.impossible(b["camera_id"], a["camera_id"], a["start_ts"] - b["end_ts"]):
        return True
    if b["start_ts"] >= a["end_ts"] and transit.impossible(a["camera_id"], b["camera_id"], b["start_ts"] - a["end_ts"]):
        return True
    return False


def split_chains(tracklets: list[dict[str, Any]], transit: TransitPrior) -> list[list[dict[str, Any]]]:
    """Greedy, chronological split into the fewest chains with no infeasible pair inside one."""
    chains: list[list[dict[str, Any]]] = []
    for t in sorted(tracklets, key=lambda d: d["start_ts"]):
        best = None
        for chain in chains:
            if all(not _infeasible(transit, t, o) for o in chain):
                if best is None or len(chain) > len(best):
                    best = chain
        if best is not None:
            best.append(t)
        else:
            chains.append([t])
    return chains


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True, type=Path)
    ap.add_argument("--apply", action="store_true", help="Write the split; otherwise only report counts.")
    args = ap.parse_args()

    settings = load_settings(args.site)
    ctx = Context.from_settings(settings)
    sp = settings.spatial
    transit = TransitPrior.load(sp.transitions_file, sp.transition_slack_s)
    if transit is None:
        print("No transit floor file for this site; nothing to check.")
        return 0

    site_id = ctx.store._site("tracklet")
    with ctx.store.engine.connect() as conn:
        rows = conn.execute(select(docs.c.id, docs.c.doc).where(docs.c.site_id == site_id, docs.c.kind == "tracklet")).all()
    tracklets = [(r[0], json.loads(r[1]) if isinstance(r[1], str) else r[1]) for r in rows]

    by_gid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, t in tracklets:
        gid = t.get("global_id")
        if gid and t.get("verdict") in ("known", "unknown"):
            by_gid[gid].append(t)

    identities_split = 0
    tracklets_demoted = 0
    for gid, items in by_gid.items():
        chains = split_chains(items, transit)
        if len(chains) <= 1:
            continue
        chains.sort(key=lambda c: (-len(c), min(x["start_ts"] for x in c)))
        keep, *rest = chains
        demoted = [t for chain in rest for t in chain]
        identities_split += 1
        tracklets_demoted += len(demoted)
        if not args.apply:
            continue
        for t in demoted:
            t["global_id"] = None
            t["verdict"] = "ambiguous"
            t.setdefault("attributes", {})["demoted_reason"] = "transit_infeasible_split_2026-12-18"
            ctx.store.put("tracklet", t["tracklet_id"], t, camera_id=t["camera_id"], ts=t["start_ts"], global_id=None, status="ambiguous")
        ident_doc = ctx.store.get("identity", gid)
        if ident_doc is not None:
            ident_doc["sightings"] = len(keep)
            ident_doc["cameras"] = sorted({t["camera_id"] for t in keep})
            ident_doc["days"] = sorted({_day(t["start_ts"]) for t in keep})
            ident_doc["first_seen"] = min(t["start_ts"] for t in keep)
            ident_doc["last_seen"] = max(t["end_ts"] for t in keep)
            ident_doc["intervals"] = [[t["start_ts"], t["end_ts"], t["camera_id"]] for t in sorted(keep, key=lambda d: d["start_ts"])][-200:]
            ctx.store.put("identity", gid, ident_doc, ts=ident_doc["first_seen"], global_id=gid, status=ident_doc.get("status") or ("provisional" if ident_doc.get("provisional") else "confirmed"))
        ctx.log.append("reid_impossible_move_split", "repair-script", {"global_id": gid, "kept": len(keep), "demoted": len(demoted)})

    mode = "Applied" if args.apply else "Dry run (pass --apply to write)"
    print(f"{mode}: {identities_split} identities split, {tracklets_demoted} tracklets demoted to ambiguous.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
