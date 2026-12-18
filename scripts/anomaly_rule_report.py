"""Which Module 1 rules fired, where and for how long, for one site.

Reads event docs from the store and reports counts by rule kind and camera, with footage time and
duration, and the object class for abandoned-object events. It never prints a bbox, a frame, a crop
or any evidence reference, so it is safe to run on campus data.

    python scripts/anomaly_rule_report.py --site configs/sites/campus_gpu.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from parallax.core.config import load_settings  # noqa: E402
from parallax.core.context import Context  # noqa: E402
from parallax.core.store import docs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True, type=Path)
    args = ap.parse_args()

    settings = load_settings(args.site)
    ctx = Context.from_settings(settings)
    site_id = ctx.store._site("event")

    with ctx.store.engine.connect() as conn:
        rows = conn.execute(
            select(docs.c.camera_id, docs.c.ts, docs.c.doc).where(
                docs.c.site_id == site_id, docs.c.kind == "event"
            )
        ).all()

    by_rule = Counter()
    by_rule_camera = Counter()
    object_labels = Counter()
    rows_out = []
    for camera_id, ts, doc_text in rows:
        e = json.loads(doc_text)
        kind = e.get("kind", "?")
        duration = round(float(e.get("ts_end", ts)) - float(e.get("ts_start", ts)), 1)
        by_rule[kind] += 1
        by_rule_camera[(kind, camera_id)] += 1
        label = e.get("payload", {}).get("object_label")
        if label:
            object_labels[label] += 1
        rows_out.append((kind, camera_id, e.get("ts_start", ts), duration))

    print(f"Site: {site_id}")
    print(f"Anomaly events: {sum(by_rule.values())}")
    print()
    print("By rule, most frequent first:")
    for kind, n in by_rule.most_common():
        print(f"  {kind}: {n}")
    print()
    print("By rule and camera:")
    for (kind, camera_id), n in sorted(by_rule_camera.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {kind} on {camera_id}: {n}")
    if object_labels:
        print()
        print("Abandoned-object events by object class:")
        for label, n in object_labels.most_common():
            print(f"  {label}: {n}")
    print()
    print("rule,camera,footage_time_s,duration_s")
    for kind, camera_id, ts_start, duration in sorted(rows_out, key=lambda r: r[2]):
        print(f"{kind},{camera_id},{ts_start:.1f},{duration}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
