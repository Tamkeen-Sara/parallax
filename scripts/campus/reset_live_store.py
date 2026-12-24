"""Archive and clear the live results of one site, for a clean live run.

The live pipeline writes people (tracklets, boxes, identities, the gallery and their vectors), events,
alerts, cases, the activity log, analysis reports, behaviour and attire records and the links from
teacher names to person ids (DEC-13) into the site's store. A cleared gallery hands the same ids to
different people, so a name link kept across a reset would name the wrong person. Runs that went wrong (for example the looped replay that shifted time, fixed in v0.6) leave
results that later runs build on. This script first exports every one of those records of the site to
a JSON lines archive in the work area, then deletes them, so the next live run starts from an empty
gallery. Configuration records such as alert rules are kept. The hash chained event log is never
touched, and neither is any footage or evidence file.

    python scripts/campus/reset_live_store.py --site configs/sites/campus_gpu.yaml --archive work/store_archive --confirm

Without ``--confirm`` it only counts what it would archive and clear.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sqlalchemy import text

from parallax.core.context import Context

LIVE_KINDS = ("tracklet", "track_boxes", "identity", "gallery_state", "companion_edge", "event", "alert", "case",
              "activity", "analysis_report", "behaviour", "attire_tag", "passage", "scene", "person_name")
LIVE_COLLECTIONS = ("reid_tracklet", "search_tracklet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", required=True)
    ap.add_argument("--archive", required=True, help="Folder in the work area for the archive")
    ap.add_argument("--confirm", action="store_true", help="Archive and delete; without it nothing changes")
    args = ap.parse_args()

    ctx = Context.load(args.site)
    site = ctx.settings.site
    from parallax.core.footage import FootageGuard  # an archive must never land inside the footage root

    out = Path(args.archive) / f"{site}_{time.strftime('%Y%m%dT%H%M%S')}"
    FootageGuard.for_roots().check_output(out)
    eng = ctx.store.engine
    with eng.connect() as c:
        docs = {k: c.execute(text("select count(*) from docs where site_id=:s and kind=:k"), {"s": site, "k": k}).scalar() for k in LIVE_KINDS}
        vecs = {k: c.execute(text("select count(*) from vectors where site_id=:s and collection=:k"), {"s": site, "k": k}).scalar() for k in LIVE_COLLECTIONS}
    print(f"site {site}: records {docs}, vectors {vecs}")
    if not args.confirm:
        print("Nothing changed; pass --confirm to archive and clear.")
        return
    out.mkdir(parents=True, exist_ok=True)
    with eng.connect() as c:
        with open(out / "docs.jsonl", "w", encoding="utf-8") as fh:
            for row in c.execute(text("select kind, id, camera_id, global_id, status, ts, doc from docs where site_id=:s and kind = any(:k)"),
                                 {"s": site, "k": list(LIVE_KINDS)}):
                fh.write(json.dumps({"kind": row[0], "id": row[1], "camera_id": row[2], "global_id": row[3], "status": row[4], "ts": row[5],
                                     "doc": row[6] if not isinstance(row[6], str) else json.loads(row[6])}, default=str) + "\n")
        with open(out / "vectors.jsonl", "w", encoding="utf-8") as fh:
            for row in c.execute(text("select collection, key, owner, camera_id, ts, dim, vec, meta from vectors where site_id=:s and collection = any(:k)"),
                                 {"s": site, "k": list(LIVE_COLLECTIONS)}):
                fh.write(json.dumps({"collection": row[0], "key": row[1], "owner": row[2], "camera_id": row[3], "ts": row[4], "dim": row[5],
                                     "vec": row[6], "meta": row[7]}, default=str) + "\n")
    with eng.begin() as c:
        nd = c.execute(text("delete from docs where site_id=:s and kind = any(:k)"), {"s": site, "k": list(LIVE_KINDS)}).rowcount
        nv = c.execute(text("delete from vectors where site_id=:s and collection = any(:k)"), {"s": site, "k": list(LIVE_COLLECTIONS)}).rowcount
    ctx.log.append("live_store_reset", "maintenance", {"site_id": site, "archive": str(out), "docs": docs, "vectors": vecs,
                                                        "deleted_docs": nd, "deleted_vectors": nv})
    print(f"site {site}: archived to {out}, deleted {nd} records and {nv} vectors")


if __name__ == "__main__":
    main()
