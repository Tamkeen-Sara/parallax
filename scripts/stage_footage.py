"""Stage the campus footage for a private Kaggle dataset, so perception can run on a Kaggle GPU.

Files are hard-linked into ``runs/kaggle_footage`` (no extra disk space): the CHIRLA recordings
with their ground-truth sidecars under ``chirla/``, the CUHK Avenue test clips and frame labels
under ``avenue/``, and the appearance bundle under ``bundles/``. ``dataset-metadata.json`` makes
it uploadable with ``kaggle datasets create -p runs/kaggle_footage --dir-mode zip``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="runs/kaggle_footage")
    ap.add_argument("--slug", default="tamkeensara/parallax-campus-footage")
    ap.add_argument("--bundle", action="append", default=[], help="bundle zip to include, repeatable")
    args = ap.parse_args(argv)
    out = Path(args.out)
    n = 0
    for f in sorted(Path("data/chirla/videos").rglob("*")):
        if f.suffix.lower() in (".avi", ".json"):
            link(f, out / "chirla" / f.relative_to("data/chirla/videos"))
            n += 1
    for f in sorted(Path("data/avenue").rglob("*.avi")):
        if "testing_videos" in f.parts:
            link(f, out / "avenue" / f.name)
            n += 1
    if Path("data/avenue/frame_labels.csv").exists():
        link(Path("data/avenue/frame_labels.csv"), out / "avenue" / "frame_labels.csv")
    for b in args.bundle:
        link(Path(b), out / "bundles" / Path(b).name)
        n += 1
    name = args.slug.split("/", 1)[1]
    (out / "dataset-metadata.json").write_text(json.dumps({"title": name, "id": args.slug, "licenses": [{"name": "other"}]}, indent=2))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"staged {n} files, {size:.0f} MB in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
