"""Add a Le2i fall camera (cam05) to the campus site, so Module 1 has real falls to detect.

Le2i (Charfi et al., research use) films single actors in rooms; the Home rooms were held out of
every fall model's training, so a fall detected here is a fair demonstration. The annotation file
of each video gives the fall's first and last frame and the actor's box on every frame
(``frame,label,x1,y1,x2,y2``, frames counted from 1). The box becomes the ground-truth sidecar the
platform already reads (``<video>.json``), so cam05 needs no person detector, and Re-ID, search
and the pose model work on clean crops. The actor's identity is not labelled, so cam05 tracklets
carry no ground-truth identity and do not enter the identity metrics.

The videos are spread over the three campus days and placed in their own zone ("home"), since
nobody walks between that room and the CHIRLA office or the Avenue walkway.

    python scripts/le2i_camera.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.parse
import zipfile
from pathlib import Path

DATASET = "tuyenldvn/falldataset-imvia"
ROOM = "Home_01"
# Le2i clips last 8 to 11 seconds, so ten are played back to back each campus day (one to two
# minutes of continuous footage, each clip with its own fall). (first clip time, video numbers).
DEFAULT_PLAN = [
    ("2023-06-02T11:16:00", list(range(1, 11))),
    ("2023-06-08T12:31:00", list(range(11, 21))),
    ("2023-06-13T13:27:00", list(range(21, 31))),
]
GAP_SECONDS = 1.0


def _download(api, remote: str, dest: Path, attempts: int = 8) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.parent / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for i in range(attempts):
        try:
            want = Path(remote).name
            zipped = next((p for p in tmp.iterdir() if urllib.parse.unquote(p.name) == want + ".zip"), None)
            if zipped is None:
                api.dataset_download_file(DATASET, remote, path=str(tmp), force=True, quiet=True)
                zipped = next((p for p in tmp.iterdir() if urllib.parse.unquote(p.name) == want + ".zip"), None)
            if zipped is not None:
                # Kaggle sends large files zipped.
                with zipfile.ZipFile(zipped) as zf:
                    member = zf.namelist()[0]
                    with zf.open(member) as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                zipped.unlink()
                return dest
            got = next(p for p in tmp.iterdir() if urllib.parse.unquote(p.name) == want)
            shutil.move(str(got), dest)
            return dest
        except Exception as e:  # the link drops often; retry
            print(f"retry {i + 1} for {remote}: {type(e).__name__}", flush=True)
    raise SystemExit(f"could not download {remote}")


def sidecar_from_annotation(text: str) -> tuple[dict, tuple[int, int]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    fall = (int(lines[0]), int(lines[1])) if "," not in lines[0] else (0, 0)
    frames: dict[str, list] = {}
    for ln in lines:
        parts = ln.split(",")
        if len(parts) < 6:
            continue
        f, x1, y1, x2, y2 = int(parts[0]), *(int(float(v)) for v in parts[2:6])
        if x2 - x1 > 4 and y2 - y1 > 4:
            frames[str(f - 1)] = [{"id": None, "bbox": [x1, y1, x2, y2]}]
    return {"frames": frames, "source": f"Le2i {ROOM}", "fall_frames": list(fall)}, fall


def camera_block(entries: list[tuple[Path, str]]) -> str:
    out = []
    for path, start in entries:
        out += [
            "- camera_id: cam05",
            "  name: Common room",
            "  location: Residence common room (Le2i Home_01)",
            "  site: campus",
            f"  source: {path.as_posix()}",
            f"  start_time: '{start}'",
        ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    from kaggle.api.kaggle_api_extended import KaggleApi

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="data/le2i/home_01")
    ap.add_argument("--site", default="configs/sites/campus.yaml")
    a = ap.parse_args(argv)
    api = KaggleApi()
    api.authenticate()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import datetime as dt

    import cv2

    entries = []
    for first, numbers in DEFAULT_PLAN:
        t = dt.datetime.fromisoformat(first)
        for n in numbers:
            video = _download(api, f"{ROOM}/{ROOM}/Videos/video ({n}).avi", out / f"video_{n:02d}.avi")
            ann = _download(api, f"{ROOM}/{ROOM}/Annotation_files/video ({n}).txt", out / f"video_{n:02d}.txt")
            side, fall = sidecar_from_annotation(ann.read_text())
            video.with_suffix(".json").write_text(json.dumps(side))
            cap = cv2.VideoCapture(str(video))
            seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1.0, cap.get(cv2.CAP_PROP_FPS))
            cap.release()
            print(f"{video}: {seconds:.1f} s, fall frames {fall}", flush=True)
            entries.append((video, t.isoformat()))
            t += dt.timedelta(seconds=seconds + GAP_SECONDS)

    site = Path(a.site)
    lines = site.read_text().splitlines(keepends=True)
    # Drop any cam05 entries from an earlier run (six-line blocks starting at "- camera_id: cam05").
    kept, skip = [], 0
    for ln in lines:
        if ln.startswith("- camera_id: cam05"):
            skip = 6
        if skip:
            skip -= 1
            continue
        kept.append(ln)
    text = "".join(kept)
    text = text.replace("\nperception:\n", "\n" + camera_block(entries) + "perception:\n", 1)
    if "home: [cam05]" not in text:
        text = text.replace("    walkway: [cam04]\n", "    walkway: [cam04]\n    home: [cam05]\n", 1)
    site.write_text(text)
    print("added cam05 to", site)
    return 0


if __name__ == "__main__":
    sys.exit(main())
