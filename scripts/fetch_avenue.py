"""Download the CUHK Avenue anomaly detection dataset from its official page.

CUHK Avenue (Lu, Shi and Jia, ICCV 2013) has 16 training and 21 testing videos at 25 fps from
one campus camera, with frame-level anomaly labels for the test set. It is released for
research use; cite the paper and do not redistribute it.

The script tries the official URLs. If they are unreachable (the CUHK server is slow and often
blocked by proxies) it prints manual instructions instead. When the ground truth is present
and SciPy is installed, it also writes ``data/avenue/frame_labels.csv`` with one row per test
frame (``video,frame,label``), which is the label format the ``anomaly-avenue`` suite reads.

Usage::

    python scripts/fetch_avenue.py [--out data/avenue]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PAGE = "http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html"
FILES = {
    "Avenue_Dataset.zip": "http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip",
    "ground_truth_demo.zip": "http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/ground_truth_demo.zip",
}

MANUAL = f"""Manual download:
  1. Open {PAGE} in a browser.
  2. Download Avenue_Dataset.zip (videos) and ground_truth_demo.zip (test labels).
  3. Put both zip files in {{out}} and run this script again with --skip-download,
     or unzip them so that {{out}}/training_videos, {{out}}/testing_videos and
     {{out}}/ground_truth_demo/testing_label_mask exist.
  4. If CUHK is unreachable, Kaggle hosts community mirrors of Avenue; record which mirror you
     used in configs/data/public.yaml so the provenance stays honest.
"""


def download(url: str, dest: Path, timeout: float = 30.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, dest.open("wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {dest.name}: {done / total:6.1%}", end="", flush=True)
        print()
        return zipfile.is_zipfile(dest)
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        print(f"  could not download {url}: {e}", file=sys.stderr)
        if dest.exists():
            dest.unlink()
        return False


def unzip(zpath: Path, out: Path) -> None:
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(out)
    # Some archives wrap everything in an extra "Avenue Dataset" folder; flatten it.
    for wrapper in out.glob("Avenue*Dataset"):
        if wrapper.is_dir():
            for child in wrapper.iterdir():
                target = out / child.name
                if not target.exists():
                    shutil.move(str(child), str(target))


def write_frame_labels(out: Path) -> int:
    """Convert testing_label_mask/<n>_label.mat (per-pixel masks) to per-frame labels."""
    masks = sorted((out).glob("**/testing_label_mask/*_label.mat"))
    if not masks:
        return 0
    try:
        from scipy.io import loadmat
    except ImportError:
        print("SciPy is not installed, so frame_labels.csv was not written (pip install scipy).", file=sys.stderr)
        return 0
    rows = ["video,frame,label"]
    for m in masks:
        vid = m.stem.split("_")[0]
        vol = loadmat(str(m))["volLabel"]
        frames = vol.ravel() if vol.dtype == object else [vol[..., i] for i in range(vol.shape[-1])]
        for i, mask in enumerate(frames):
            rows.append(f"{int(vid):02d},{i},{int(mask.any())}")
    (out / "frame_labels.csv").write_text("\n".join(rows) + "\n")
    return len(rows) - 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download CUHK Avenue (research use only).")
    p.add_argument("--out", default="data/avenue")
    p.add_argument("--skip-download", action="store_true", help="only unzip archives already in --out")
    p.add_argument("--timeout", type=float, default=30.0)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ok = True
    for name, url in FILES.items():
        dest = out / name
        if dest.exists() and zipfile.is_zipfile(dest):
            print(f"{name} already present")
            continue
        if args.skip_download:
            ok = False
            continue
        print(f"downloading {url}")
        ok = download(url, dest, args.timeout) and ok
    if not ok:
        print("The official page could not be reached or a file is missing.\n" + MANUAL.format(out=out), file=sys.stderr)
        if not any(out.glob("*.zip")) and not (out / "testing_videos").exists():
            return 3
    for z in sorted(out.glob("*.zip")):
        print(f"unzipping {z.name}")
        unzip(z, out)
    n_test = len(list(out.glob("**/testing_videos/*.avi")))
    print(f"{n_test} test videos in {out}")
    n = write_frame_labels(out)
    if n:
        print(f"wrote {n} frame labels to {out / 'frame_labels.csv'}")
    print("Avenue is for research use only. Cite Lu, Shi and Jia, ICCV 2013, and do not redistribute it.")
    return 0 if n_test else 3


if __name__ == "__main__":
    sys.exit(main())
