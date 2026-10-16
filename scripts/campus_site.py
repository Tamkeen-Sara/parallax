"""Write the campus demonstration site: CHIRLA's office cameras plus the CUHK Avenue walkway.

No public dataset has everything the platform does: CHIRLA has identities across cameras and
days but no incidents, and CUHK Avenue has labelled incidents but one camera and no identities.
This site runs both as one campus on one clock, so every module processes every camera together,
as it would on a real campus, and each module is scored on the cameras that carry its ground
truth: Module 2 and the search index on CHIRLA, Module 1 on Avenue.

The Avenue test clips (about ten minutes) are spread over the CHIRLA recording days as a fourth
camera, back to back from each day's first session. CHIRLA frames carry ground-truth boxes;
Avenue frames have none, so the site uses the sidecar detector with a fallback detector.

    python scripts/campus_site.py                                   # from configs/sites/chirla_long.yaml
    python scripts/campus_site.py --fallback rfdetr --pose rtmpose  # on the GPU workstation
"""

from __future__ import annotations

import argparse
import glob
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import yaml

HEADER = """# Campus demonstration site, written by scripts/campus_site.py: CHIRLA office cameras (cam01 to
# cam03, identities across cameras and days, CC BY 4.0) and the CUHK Avenue walkway (cam04,
# labelled incidents, research use) on one clock. Module 2 and search are scored on CHIRLA,
# Module 1 on Avenue. CHIRLA frames use their ground-truth boxes; Avenue frames use the
# fallback detector ({fallback}).
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="configs/sites/chirla_long.yaml")
    ap.add_argument("--avenue", default="data/avenue")
    ap.add_argument("--out", default="configs/sites/campus.yaml")
    ap.add_argument("--fallback", default="motion", help="detector for cameras without ground-truth boxes: motion or rfdetr")
    ap.add_argument("--pose", default=None, help="override the pose backend, for example rtmpose")
    args = ap.parse_args(argv)

    site = yaml.safe_load(Path(args.base).read_text())
    clips = sorted(glob.glob(f"{args.avenue}/**/testing_videos/*.avi", recursive=True))
    if not clips:
        print(f"no Avenue test videos under {args.avenue}; run scripts/fetch_avenue.py first", file=sys.stderr)
        return 2
    days: dict[str, datetime] = {}
    for cam in site["cameras"]:
        start = datetime.fromisoformat(str(cam["start_time"]))
        day = start.strftime("%Y-%m-%d")
        days[day] = min(days.get(day, start), start)
    day_starts = [days[d] for d in sorted(days)]
    per_day = -(-len(clips) // len(day_starts))
    cameras = list(site["cameras"])
    for i, clip in enumerate(clips):
        day = i // per_day
        if i % per_day == 0:
            t = day_starts[day]
        cameras.append({
            "camera_id": "cam04", "name": "Avenue walkway", "location": "Campus walkway (CUHK Avenue)", "site": "campus",
            "source": Path(clip).as_posix(), "start_time": t.isoformat(),
        })
        cap = cv2.VideoCapture(clip)
        seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25.0)
        cap.release()
        t = t + timedelta(seconds=seconds + 1)
    for c in cameras:
        c["site"] = "campus"
    site["site"] = "campus"
    site["cameras"] = cameras
    site.setdefault("perception", {})
    site["perception"]["detector"] = "sidecar"
    site["perception"]["fallback_detector"] = args.fallback
    if args.pose:
        site["perception"]["pose"] = args.pose
    site["reid"]["site_calibration"] = "runs/calibration/reid_campus.json"
    site["store"] = {"url": "sqlite:///runs/campus/parallax.db", "evidence_dir": "runs/campus/evidence", "eventlog_path": "runs/campus/eventlog.jsonl", "artifacts_dir": "artifacts"}
    Path(args.out).write_text(HEADER.format(fallback=args.fallback) + yaml.safe_dump(site, sort_keys=False))
    print(f"wrote {args.out}: {len(cameras) - len(clips)} CHIRLA recordings and {len(clips)} Avenue clips over {len(day_starts)} days")
    return 0


if __name__ == "__main__":
    sys.exit(main())
