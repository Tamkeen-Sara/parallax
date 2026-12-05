"""Build contact sheets of the on-screen clock strip of videos whose names carry no time (read only).

    python scripts/gt/clock_montage.py --footage <folder> --cameras F01 --out runs/gt/clockread

Each sheet shows the top band of the first frame of up to 40 files, numbered; sheet_<camera>_<n>.csv maps
numbers to files. A person (or a careful reader) types the times into clock_times.csv, which becomes the
resolver for parallax data index. Nothing is written inside the footage folder.
"""
from __future__ import annotations
import argparse, csv, datetime as dt, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]


def strip(video: Path, band: str = "top"):
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "f.png"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", "0.5", "-i", str(video), "-frames:v", "1",
                        "-vf", ("crop=iw:ih*0.045:0:0" if band == "top" else "crop=iw*0.5:ih*0.05:0:ih*0.94") + ",scale=1400:-1", "-y", str(png)], capture_output=True, timeout=120)
        return Image.open(png).convert("RGB") if png.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--footage", default=os.environ.get("PARALLAX_FOOTAGE"))
    ap.add_argument("--index", default="runs/gt/inventory/index/footage_index.csv")
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--from", dest="d0", default="2026-09-17")
    ap.add_argument("--to", dest="d1", default="2026-10-14")
    ap.add_argument("--out", default="runs/gt/clockread")
    ap.add_argument("--per-sheet", type=int, default=40)
    ap.add_argument("--bottom", default="F05", help="cameras whose clock is at the bottom left")
    a = ap.parse_args()
    foot, out = Path(a.footage).resolve(), (ROOT / a.out).resolve()
    if foot in out.parents or out == foot:
        sys.exit("refusing to write inside the footage folder")
    out.mkdir(parents=True, exist_ok=True)
    d0, d1 = dt.date.fromisoformat(a.d0), dt.date.fromisoformat(a.d1)
    for cam in a.cameras.split(","):
        rows = []
        for r in csv.DictReader(open(ROOT / a.index, encoding="utf-8")):
            m = re.search(r"/(\d{1,2} \w{3} \d{4})/", "/" + r["rel_path"])
            if r["start_time"] or r["camera_code"] != cam or not m:
                continue
            if d0 <= dt.datetime.strptime(m.group(1), "%d %b %Y").date() <= d1:
                rows.append(r)
        with ThreadPoolExecutor(4) as ex:
            imgs = list(ex.map(lambda r: strip(foot / r["rel_path"], "bottom" if cam in a.bottom.split(",") else "top"), rows))
        for s in range(0, len(rows), a.per_sheet):
            part = list(zip(rows, imgs))[s:s + a.per_sheet]
            h = sum((im.height if im else 30) for _, im in part)
            sheet = Image.new("RGB", (1460, h), "white")
            y = 0
            with open(out / f"sheet_{cam}_{s // a.per_sheet + 1}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["n", "rel_path", "duration_s"])
                for i, (r, im) in enumerate(part, 1):
                    ImageDraw.Draw(sheet).text((5, y + 5), str(i), fill="red")
                    if im:
                        sheet.paste(im, (60, y))
                    y += im.height if im else 30
                    w.writerow([i, r["rel_path"], r["duration_s"]])
            sheet.save(out / f"sheet_{cam}_{s // a.per_sheet + 1}.png")
        print(cam, len(rows), "files")


if __name__ == "__main__":
    main()
