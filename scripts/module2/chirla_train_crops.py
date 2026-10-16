"""Person crops from the CHIRLA sequences that the campus site does not replay, for training.

The campus site replays seq_000, 002, 004, 006 and 007, which CHIRLA's own long-term protocol
puts in its test fold. Training on crops from the other sequences (different days and sessions
of the same 22 people) follows CHIRLA's long-term training protocol, whose official training
fold is seq_020, and keeps the campus evaluation clean. The official training fold has only a few
hundred images, so crops are cut from the full annotated videos of every camera instead.

Each video and its annotation file are downloaded from the gated Hugging Face dataset, every
``--every``-th annotated frame is cropped, at most ``--per-track`` crops are kept per person,
camera and sequence, and the video is deleted again. Crops are written in Market-1501 form,
``bounding_box_train/<pid>_c<seq*10+camera>_<frame>.jpg``, so the training pipeline reads them
with its ``market1501`` reader.

    python scripts/module2/chirla_train_crops.py --out data/chirla_train
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2

REPO = "bdager/CHIRLA"
CAMPUS = {"seq_000", "seq_002", "seq_004", "seq_006", "seq_007"}
DEFAULT_SEQS = ["seq_001", "seq_020", "seq_025", "seq_026"]


def crops_for_video(video: Path, ann: dict, seq_no: int, cam: int, out: Path, every: int, per_track: int, min_h: int) -> int:
    kept: Counter = Counter()
    want = {int(f) for f in ann if int(f) % every == 0}
    cap = cv2.VideoCapture(str(video))
    n = 0
    idx = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        if idx not in want:
            continue
        for p in ann.get(str(idx), []):
            pid = int(p["id"])
            if pid < 0 or kept[pid] >= per_track:
                continue
            x1, y1, x2, y2 = (int(v) for v in p["BboxP"])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
            if y2 - y1 < min_h or x2 - x1 < min_h // 4:
                continue
            crop = img[y1:y2, x1:x2]
            name = f"{pid:04d}_c{seq_no * 10 + cam}_{idx:06d}.jpg"
            cv2.imwrite(str(out / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            kept[pid] += 1
            n += 1
    cap.release()
    return n


def main(argv: list[str] | None = None) -> int:
    from huggingface_hub import HfApi, HfFileSystem

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fetch_chirla import fetch_file  # CHIRLA file names contain colons; it writes them with hyphens

    fs = HfFileSystem()

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="data/chirla_train")
    ap.add_argument("--seqs", nargs="*", default=DEFAULT_SEQS)
    ap.add_argument("--every", type=int, default=10, help="crop every n-th annotated frame")
    ap.add_argument("--per-track", type=int, default=60, help="most crops per person, camera and sequence")
    ap.add_argument("--min-height", type=int, default=48)
    ap.add_argument("--cache", default="data/chirla/_download")
    a = ap.parse_args(argv)

    bad = CAMPUS & set(a.seqs)
    if bad:
        raise SystemExit(f"{sorted(bad)} are replayed by the campus site; training on them would leak the test footage")
    out = Path(a.out) / "bounding_box_train"
    out.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    total = 0
    log = []
    for seq in a.seqs:
        seq_no = int(seq.split("_")[1])
        videos = sorted(f for f in files if f.startswith(f"videos/{seq}/") and f.endswith(".avi"))
        for v in videos:
            stem = Path(v).stem
            cam = int(re.search(r"camera_(\d+)", stem).group(1))
            ann_name = f"annotations/{seq}/{stem.replace(':', '-')}.json"
            ann_file = next((f for f in files if f.startswith(f"annotations/{seq}/") and Path(f).stem.replace(":", "-") == stem.replace(":", "-")), None)
            if ann_file is None:
                print(f"skip {v}: no annotation ({ann_name})", flush=True)
                continue
            ann = json.loads(fetch_file(fs, ann_file, Path(a.cache)).read_text())
            vpath = fetch_file(fs, v, Path(a.cache))
            n = crops_for_video(vpath, ann, seq_no, cam, out, a.every, a.per_track, a.min_height)
            vpath.unlink(missing_ok=True)
            total += n
            log.append({"video": v, "crops": n})
            print(f"{v}: {n} crops (total {total})", flush=True)
    ids = {p.name.split("_")[0] for p in out.glob("*.jpg")}
    (Path(a.out) / "SOURCE.json").write_text(json.dumps({"dataset": REPO, "licence": "CC BY 4.0", "sequences": a.seqs, "excluded_campus_sequences": sorted(CAMPUS), "every": a.every, "per_track": a.per_track, "crops": total, "identities": len(ids), "videos": log}, indent=2))
    print(f"{total} crops of {len(ids)} identities in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
