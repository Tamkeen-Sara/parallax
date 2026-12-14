"""Prepare a CHIRLA site: download chosen recordings, convert ground truth, write the site file.

CHIRLA ships one annotation file per video, mapping each frame number to the people in it with
their CHIRLA identity and box: ``{"1861": [{"id": 9, "BboxP": [x1, y1, x2, y2]}]}``. Frame
numbers start at 1, while OpenCV counts video frames from 0, so key k describes video frame
k - 1 (checked by drawing the boxes on a fast-moving person). Identities are the same across
cameras and sessions, which is what makes CHIRLA useful for the cross-day identity suite.

This script writes, next to each video, the sidecar file the platform already reads for ground
truth (``<video>.json`` with ``{"frames": {"<frame index>": [{"id": ..., "bbox": [...]}]}}``),
then a site file that lists every recording with its start time. Session folders carry clock
times with colons, which Windows does not allow in file names, so local names use hyphens.

The default subset is two sessions eleven days apart (2 and 13 June 2023), cameras 1 to 3,
about 530 MB. Four people appear on both days, three only on the second, so it tests known,
returning and new identities. Needs HF_TOKEN with the CHIRLA conditions accepted.

Usage::

    HF_TOKEN=hf_xxx python scripts/chirla_site.py
    python scripts/chirla_site.py --sessions seq_002 seq_006 --cameras 1 2 3 --detector sidecar
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fetch_chirla", HERE / "fetch_chirla.py")
fetch_chirla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_chirla)

NAME_RE = re.compile(r"camera_(\d+)_(\d{4}-\d\d-\d\d)-(\d\d):(\d\d):(\d\d)\.(avi|json)$")
FRAME_KEY_OFFSET = 1  # annotation key k is video frame k - 1


def parse_name(repo_path: str) -> tuple[int, datetime]:
    m = NAME_RE.search(repo_path)
    if not m:
        raise ValueError(f"not a CHIRLA camera file name: {repo_path}")
    cam, day, hh, mm, ss = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
    return int(cam), datetime.strptime(f"{day} {hh}:{mm}:{ss}", "%Y-%m-%d %H:%M:%S")


def convert_annotations(ann: dict[str, list[dict]], camera_id: str, start: datetime, fps: float) -> dict:
    """CHIRLA per-frame annotations to the platform's sidecar format."""
    frames: dict[str, list[dict]] = {}
    for key, people in ann.items():
        idx = int(key) - FRAME_KEY_OFFSET
        if idx < 0 or not people:
            continue
        frames[str(idx)] = [{"id": f"C{int(p['id']):02d}", "bbox": [float(v) for v in p["BboxP"]]} for p in people]
    return {"camera_id": camera_id, "fps": fps, "start_time": start.isoformat(), "source": "CHIRLA (CC BY 4.0)", "frames": frames, "objects": []}


def site_config(recordings: list[dict], detector: str, pose: str) -> dict:
    return {
        "site_id": "chirla_b",  # site B of Phase A
        # CHIRLA is public data, so a hosted model API may be used here as an experiment.
        "data_class": "public",
        "cameras": recordings,
        "perception": {"detector": detector, "pose": pose, "tracker": "bytetrack", "sample_fps": 5, "min_person_height": 40, "track_lost_seconds": 1.5},
        # People sit in view for minutes in this office, so long stays are cut into chunks to give them an id.
        "reid": {"embedder": "auto", "site_calibration": "runs/calibration/reid_chirla.json", "max_tracklet_seconds": 40},
        "activity": {"window_seconds": 60},
        "agent": {
            "provider": "groq", "model": "openai/gpt-oss-120b", "api_key_env": "GROQ_API_KEY",
            "input_cost_per_mtok": 0.0, "output_cost_per_mtok": 0.0,
            "fallback_provider": "groq", "fallback_model": "qwen/qwen3.8-27b",
        },
        "store": {"url": "sqlite:///runs/chirla/parallax.db", "evidence_dir": "runs/chirla/evidence", "eventlog_path": "runs/chirla/eventlog.jsonl", "artifacts_dir": "artifacts"},
        "live": {"realtime": True, "speed": 1.0},
    }


HEADER = """# CHIRLA site, written by scripts/chirla_site.py. Real office footage (Bort et al., Scientific
# Data 2025, CC BY 4.0), with ground-truth identities shared across cameras and sessions.
# Detection reads the converted CHIRLA boxes ({detector}), the ground-truth boxes protocol, so the
# identity numbers measure Re-ID rather than detector errors. CHIRLA has no keypoints, so the
# gait channel abstains here. On the GPU workstation, set detector: rfdetr and pose: rtmpose for
# the full perception stack; the sidecar files still supply ground truth for the identity suite.
"""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download CHIRLA recordings and write a site file (needs HF_TOKEN).")
    p.add_argument("--sessions", nargs="+", default=["seq_002", "seq_006"])
    p.add_argument("--cameras", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--out", default="data/chirla")
    p.add_argument("--site-file", default="configs/sites/chirla.yaml")
    p.add_argument("--detector", default="sidecar", help="sidecar (ground-truth boxes) or rfdetr")
    p.add_argument("--pose", default="sidecar", help="sidecar or rtmpose")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("HF_TOKEN is not set.\n" + fetch_chirla.GUIDANCE, file=sys.stderr)
        return 2
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=token)
    out = Path(args.out)
    recordings = []
    for seq in args.sessions:
        for cam in args.cameras:
            matches = fs.glob(f"datasets/{fetch_chirla.REPO}/videos/{seq}/camera_{cam}_*.avi")
            if not matches:
                print(f"no video for {seq} camera {cam}", file=sys.stderr)
                continue
            video = matches[0].split(f"{fetch_chirla.REPO}/", 1)[1]
            ann_path = video.replace("videos/", "annotations/").replace(".avi", ".json")
            cam_no, start = parse_name(video)
            camera_id = f"cam{cam_no:02d}"
            size = fs.info(matches[0])["size"] / 1e6
            print(f"{seq} {camera_id} {start:%Y-%m-%d %H:%M:%S}  {size:.0f} MB")
            if args.dry_run:
                continue
            local_video = fetch_chirla.fetch_file(fs, video, out)
            local_ann = fetch_chirla.fetch_file(fs, ann_path, out)
            import cv2

            cap = cv2.VideoCapture(str(local_video))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
            sidecar = convert_annotations(json.loads(local_ann.read_text()), camera_id, start, fps)
            local_video.with_suffix(".json").write_text(json.dumps(sidecar))
            recordings.append({
                "camera_id": camera_id,
                "name": f"CHIRLA camera {cam_no}",
                "location": f"Office, camera {cam_no}",
                "site": "chirla_b",
                "source": local_video.as_posix(),
                "start_time": start.isoformat(),
            })
    if args.dry_run:
        return 0
    if not recordings:
        print("Nothing was downloaded, so no site file was written.", file=sys.stderr)
        return 3
    site = Path(args.site_file)
    site.write_text(HEADER.format(detector=args.detector) + yaml.safe_dump(site_config(recordings, args.detector, args.pose), sort_keys=False))
    print(f"Wrote {site} with {len(recordings)} recordings. Next: parallax reid calibrate --site {site}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
