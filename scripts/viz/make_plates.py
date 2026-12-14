"""Build an empty background plate for each campus camera, for the 3D site view (docs/mvp/reference/seecs3d.html).

    python scripts/viz/make_plates.py --footage <footage_root> --date 2026-10-08
    python scripts/viz/make_plates.py --footage <footage_root> --date 2026-10-08 --cameras F10 --step 60 --mask-people

For one date, one frame is read every --step seconds between --from and --to on each camera. The per pixel median of
those frames removes people who move, so the plate shows the room or corridor without anyone in it. With --mask-people,
person boxes from a small YOLO detector are left out of the median first, which also removes people who sit still for
a whole class. The footage is only read. Outputs go to runs/viz/plates (ignored by git), one folder per camera:

    <cam>/plate.jpg     the median plate, the one the 3D view uses
    <cam>/cleanest.jpg  the single sampled frame closest to the plate, as a sharper fallback
    <cam>/samples.jpg   a contact sheet of the frames used, to check the result by eye

Plates may be used in the 3D views and shareable pages (CLAUDE.md rule 3). They are not committed: runs/ is ignored.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from parallax.core.footage import FootageWriteRefused  # noqa: E402
from parallax.pipelines.gt.clips import decode_span, sources_by_camera  # noqa: E402
from parallax.pipelines.gt.common import CAMPUS_TZ, GtError, footage_root, read_csv, safe_output  # noqa: E402

DEFAULT_CAMERAS = "F01,F02,F03,F04,F05,F08,F09,F10"


def sample_times(date: str, start: str, end: str, step: float) -> list[float]:
    a = datetime.fromisoformat(f"{date}T{start}").replace(tzinfo=CAMPUS_TZ).timestamp()
    b = datetime.fromisoformat(f"{date}T{end}").replace(tzinfo=CAMPUS_TZ).timestamp()
    return list(np.arange(a, b, step))


def grab(sources, root: Path, t: float, width: int) -> np.ndarray | None:
    """The first decodable frame at or just after clock time t, resized to the given width."""
    for s in sources:
        if s.start <= t < s.start + s.duration - 1.0:
            off = t - s.start
            try:
                for frame in decode_span(root / s.rel_path, off, off + 2.0):
                    img = frame.to_image()
                    h = round(img.height * width / img.width)
                    return np.asarray(img.convert("RGB").resize((width, h), Image.BILINEAR))
            except Exception as e:  # a damaged stretch of a recorder file; skip this sample
                print(f"    skipped {s.rel_path} at {off:.0f} s: {e}")
            return None
    return None


def person_mask(model, img: np.ndarray, pad: int = 8) -> np.ndarray:
    """True where a detected person (with a small margin) covers the pixel."""
    mask = np.zeros(img.shape[:2], dtype=bool)
    for box in model(img, classes=[0], conf=0.25, verbose=False)[0].boxes.xyxy.cpu().numpy():
        x0, y0, x1, y1 = box.astype(int)
        mask[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = True
    return mask


def contact_sheet(frames: list[np.ndarray], cols: int = 8, thumb: int = 240) -> Image.Image:
    h = round(frames[0].shape[0] * thumb / frames[0].shape[1])
    rows = -(-len(frames) // cols)
    sheet = Image.new("RGB", (cols * thumb, rows * h), "black")
    for i, f in enumerate(frames):
        sheet.paste(Image.fromarray(f).resize((thumb, h)), ((i % cols) * thumb, (i // cols) * h))
    return sheet


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--footage", help="footage folder (read only); or set PARALLAX_FOOTAGE")
    ap.add_argument("--inventory", default="runs/gt/inventory/files.csv")
    ap.add_argument("--date", required=True, help="campus date, for example 2026-10-08")
    ap.add_argument("--cameras", default=DEFAULT_CAMERAS)
    ap.add_argument("--from", dest="start", default="07:30:00", help="first clock time sampled")
    ap.add_argument("--to", dest="end", default="18:00:00", help="last clock time sampled")
    ap.add_argument("--step", type=float, default=300.0, help="seconds between samples")
    ap.add_argument("--width", type=int, default=1280, help="plate width in pixels")
    ap.add_argument("--mask-people", action="store_true", help="leave detected people out of the median (needs ultralytics)")
    ap.add_argument("--out", default="runs/viz/plates")
    args = ap.parse_args()

    try:
        root = footage_root(args.footage)
        out = safe_output(args.out, root)
        by_cam = sources_by_camera(read_csv(args.inventory))
    except (GtError, FootageWriteRefused, FileNotFoundError) as e:
        print(f"Error: {e}")
        return 2

    model = None
    if args.mask_people:
        try:
            from ultralytics import YOLO
        except ImportError:
            print("Error: --mask-people needs ultralytics (pip install ultralytics)")
            return 2
        model = YOLO("yolov8n.pt")

    times = sample_times(args.date, args.start, args.end, args.step)
    failed = 0
    for cam in [c.strip() for c in args.cameras.split(",") if c.strip()]:
        sources = by_cam.get(cam, [])
        frames, masks = [], []
        for t in times:
            f = grab(sources, root, t, args.width)
            if f is None:
                continue
            frames.append(f)
            masks.append(person_mask(model, f) if model else np.zeros(f.shape[:2], dtype=bool))
        if len(frames) < 5:
            print(f"{cam}: only {len(frames)} frames on {args.date}; pick another date")
            failed += 1
            continue
        stack = np.stack(frames).astype(np.float32)
        stack[np.stack(masks)] = np.nan
        plate = np.nanmedian(stack, axis=0)
        holes = np.isnan(plate).any(axis=2)  # covered by a person in every frame
        if holes.any():
            plate[holes] = np.median(np.stack(frames), axis=0)[holes]
        plate = plate.clip(0, 255).astype(np.uint8)
        dist = [np.abs(f.astype(np.int16) - plate).mean() for f in frames]

        d = out / cam
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(plate).save(d / "plate.jpg", quality=92)
        Image.fromarray(frames[int(np.argmin(dist))]).save(d / "cleanest.jpg", quality=92)
        contact_sheet(frames).save(d / "samples.jpg", quality=80)
        print(f"{cam}: {len(frames)} frames, {holes.mean():.1%} of pixels always covered, wrote {d}")
    print(f"done; {failed} camera(s) without enough frames")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
