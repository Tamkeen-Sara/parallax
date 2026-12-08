"""Make the media for the real footage 3D references from the ground truth clips (runs/gt/clips).

    python scripts/viz/clip_media.py                  # loops and plates for every camera
    python scripts/viz/clip_media.py --mask-people    # leave detected people out of the plates (needs ultralytics)

For each camera the script picks one dense clip, writes a 16 second loop at 960 px (loop_<cam>.mp4), and builds an
empty room plate (plate_<cam>.jpg) as the per pixel median of stills taken every 5 seconds from all of that camera's
clips. The clips are only read. Everything is written to runs/viz/media, which git ignores. The 3D references in
docs/mvp/reference/*_real.html load their media from there when opened from disk.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def stills(clip: Path, every: float = 5.0, width: int = 1280) -> list[np.ndarray]:
    """Frames every few seconds, decoded with ffmpeg to raw RGB in memory (nothing is written next to the clip)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(clip)], capture_output=True, text=True, check=True).stdout.strip()
    w, h = map(int, probe.split(",")[:2])
    height = round(h * width / w / 2) * 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(clip), "-vf", f"fps={1 / every},scale={width}:{height}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (width * height * 3)
    return [np.frombuffer(raw, np.uint8, width * height * 3, i * width * height * 3).reshape(height, width, 3) for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", default="runs/gt/clips")
    ap.add_argument("--out", default="runs/viz/media")
    ap.add_argument("--mask-people", action="store_true")
    args = ap.parse_args()
    clips, out = ROOT / args.clips, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    by_cam: dict[str, list[Path]] = defaultdict(list)
    for meta in sorted(clips.glob("D*.json")):
        by_cam[json.loads(meta.read_text())["camera"]].append(meta.with_suffix(".mp4"))

    model = None
    if args.mask_people:
        from ultralytics import YOLO
        model = YOLO("yolov8s.pt")

    for cam, mp4s in sorted(by_cam.items()):
        busy = sorted(mp4s, key=lambda p: p.stat().st_size)[len(mp4s) * 3 // 4]
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(busy), "-t", "16", "-vf", "scale=960:-2", "-an",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(out / f"loop_{cam}.mp4")], check=True)
        frames = [f for p in mp4s for f in stills(p)]
        stack = np.stack(frames).astype(np.float32)
        if model is not None:
            for i, f in enumerate(frames):
                for b in model(f, classes=[0], conf=0.2, verbose=False, imgsz=1280)[0].boxes.xyxy.cpu().numpy():
                    x0, y0, x1, y1 = b.astype(int)
                    stack[i, max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10] = np.nan
        plate = np.nanmedian(stack, axis=0)
        holes = np.isnan(plate).any(axis=2)
        plate[holes] = np.median(np.stack(frames), axis=0)[holes]
        img = Image.fromarray(plate.clip(0, 255).astype(np.uint8))
        img.resize((1600, round(1600 * img.height / img.width))).save(out / f"plate_{cam}.jpg", quality=84)
        print(f"{cam}: loop from {busy.name}, plate from {len(frames)} stills of {len(mp4s)} clips")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
