"""Label classroom behaviour with the local vision model, for the class analytics.

Every ``--every`` seconds of footage, each person Module 2 tracked on each classroom camera is cropped
from the recording and labelled by Qwen3-VL-2B on the lab network (role, posture, activity, teacher
activity, objects). The records go to the site's store through ``Store``; a rerun skips what is
already labelled. Run it after the live pipeline has processed the range, so the people exist.

    python scripts/campus/label_behaviour.py --site configs/sites/campus_gpu.yaml --vlm http://localhost:8081/v1 --every 120

Only counts are printed; no label, crop or description of a person is.
"""

from __future__ import annotations

import argparse
import time

from parallax.analytics import public
from parallax.analytics.behaviour_vlm import VlmLabeller, label_range, recording_frames
from parallax.core.context import Context


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", required=True)
    ap.add_argument("--vlm", help="OpenAI-compatible vision model endpoint; defaults to agent.vlm_base_url")
    ap.add_argument("--model", default=None, help="Model name on that server; defaults to agent.vlm_model")
    ap.add_argument("--every", type=float, default=120.0, help="Seconds of footage between samples")
    ap.add_argument("--cameras", nargs="*", help="Cameras to label; defaults to the classroom cameras of the room map")
    ap.add_argument("--from-ts", type=float, default=None)
    ap.add_argument("--to-ts", type=float, default=None)
    args = ap.parse_args()

    ctx = Context.load(args.site)
    s = ctx.settings
    base = args.vlm or s.agent.vlm_base_url
    if not base:
        raise SystemExit("No vision model endpoint: pass --vlm or set agent.vlm_base_url.")
    labeller = VlmLabeller(base, args.model or s.agent.vlm_model, s.data_class, tuple(s.agent.lab_hosts))
    cameras = args.cameras
    if not cameras:
        from parallax.analytics.campus import timetable_of

        tt = timetable_of(ctx)
        configured = {c.camera_id for c in s.cameras}
        cameras = sorted(c for c in configured if tt.rooms.room_kind.get(tt.rooms.room_of(c) or "") == "classroom") if tt else sorted(configured)
    lo, hi = public.data_range(ctx)
    ts_from = args.from_ts if args.from_ts is not None else lo
    ts_to = args.to_ts if args.to_ts is not None else hi
    if ts_from is None or ts_to is None:
        raise SystemExit("The store holds no tracklets yet; run the live pipeline over the range first.")
    print(f"site {s.site}: labelling {cameras} every {args.every:.0f} s")
    t0 = time.time()
    counts = label_range(ctx, cameras, ts_from, ts_to, args.every, recording_frames(ctx), labeller, say=print)
    print(f"site {s.site}: done in {time.time() - t0:.0f} s: {counts}")
    # With new teacher labels, the links from timetable teachers to person ids are worked out again (DEC-13).
    from parallax.analytics.teachers import infer_links

    print(f"site {s.site}: teacher links {infer_links(ctx)}")


if __name__ == "__main__":
    main()
