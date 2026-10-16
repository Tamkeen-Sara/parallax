"""Prepare the RSTPReid test split for the search-rstpreid evaluation suite.

RSTPReid (Zhu et al., 2021) has 20,505 person images of 4,101 identities, each with two
captions. Its test split is 1,000 images of 200 identities and 2,000 captions. This script
reads the dataset zip (for example the Kaggle mirror hoanggvo/rstpreid) or an unpacked folder,
copies only the test images, and writes two files:

* ``test_gallery.jsonl``: one line per test image, ``{"id", "path", "person_id"}``, where
  ``path`` is relative to the output folder.
* ``test_queries.jsonl``: one line per test caption, ``{"query", "positives", "image_id",
  "person_id"}``. ``positives`` lists every gallery image of the described person, which is the
  standard text-to-person protocol (any image of the right person counts as a hit).

Usage::

    kaggle datasets download hoanggvo/rstpreid -p data/rstpreid/_download
    python scripts/module3/prepare_rstpreid_test.py --source data/rstpreid/_download/rstpreid.zip
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path


def _reader(source: Path):
    """Return (captions entries, a function that copies one image by its relative path to a destination)."""
    if source.is_file():
        zf = zipfile.ZipFile(source)
        names = zf.namelist()
        caps = next(n for n in names if n.endswith("data_captions.json"))
        prefix = caps[: -len("data_captions.json")]
        entries = json.loads(zf.read(caps))

        def copy(rel: str, dest: Path) -> None:
            with zf.open(f"{prefix}imgs/{rel}") as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)

        return entries, copy
    caps = next(source.rglob("data_captions.json"))
    entries = json.loads(caps.read_text(encoding="utf-8"))

    def copy(rel: str, dest: Path) -> None:
        shutil.copyfile(caps.parent / "imgs" / rel, dest)

    return entries, copy


def prepare(source: Path, out: Path, split: str = "test") -> dict[str, int]:
    entries, copy = _reader(source)
    test = [e for e in entries if e["split"] == split]
    if not test:
        raise SystemExit(f"no entries with split {split!r} in {source}")
    (out / "imgs").mkdir(parents=True, exist_ok=True)
    by_person: dict[int, list[str]] = defaultdict(list)
    gallery = []
    for e in test:
        dest = out / "imgs" / e["img_path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            copy(e["img_path"], dest)
        by_person[int(e["id"])].append(e["img_path"])
        gallery.append({"id": e["img_path"], "path": f"imgs/{e['img_path']}", "person_id": int(e["id"])})
    queries = [
        {"query": c, "positives": by_person[int(e["id"])], "image_id": e["img_path"], "person_id": int(e["id"])}
        for e in test
        for c in e["captions"]
    ]
    (out / f"{split}_gallery.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gallery), encoding="utf-8")
    (out / f"{split}_queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in queries), encoding="utf-8")
    size = sum(p.stat().st_size for p in (out / "imgs").rglob("*") if p.is_file())
    return {"images": len(gallery), "identities": len(by_person), "queries": len(queries), "image_bytes": size}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, type=Path, help="the RSTPReid zip, or a folder that contains data_captions.json and imgs/")
    ap.add_argument("--out", default=Path("data/rstpreid"), type=Path)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()
    stats = prepare(args.source, args.out, args.split)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
