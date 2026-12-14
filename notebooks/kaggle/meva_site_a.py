# Phase A task D1: build MEVA site A on Kaggle.
#
# Run it from the laptop with:
#     parallax kaggle run notebooks/kaggle/meva_site_a.py --internet --out runs/kaggle/meva-site-a
# It needs Internet and no GPU. It repeats the site A selection with the committed rules and seed
# (scripts/meva/select_subset.py prints the same list), downloads only those clips from the public
# MEVA bucket, adds the metadata, camera models, activity annotations, GPS logs, MEVID annotations
# and the site model, and writes manifest.json with every file, its size and SHA-256, the licence
# and the selection. Everything lands in /kaggle/working/meva_a, which later Kaggle runs attach as
# this kernel's output (kernel source), for example the D2 perception cache.
#
# Public data only: MEVA and MEVID are CC BY 4.0. No campus data is involved.

import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

from parallax.pipelines.data import meva

OUT = Path("/kaggle/working/meva_a")
CACHE = Path("/kaggle/tmp/meva_metadata")
REPO = meva.REPO
BUCKET = meva.BUCKET
# The committed selection: configs/meva/site_a_selection.json was written with these rules.
RULES = {"days": 2, "window_slots": 24, "min_coverage": 0.3, "min_cameras": 8, "max_cameras": 12, "seed": 0}

started = time.time()
sel = meva.select(CACHE, **RULES)
print(f"{len(sel['clips'])} clips, {sel['total_bytes'] / 1e9:.1f} GB, cameras {[c['camera'] for c in sel['cameras']]}")

files = []


def add(path: Path, source: str, kind: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    files.append({"path": path.relative_to(OUT).as_posix(), "bytes": path.stat().st_size, "sha256": h.hexdigest(), "source": source, "kind": kind})


# Videos.
for i, c in enumerate(sel["clips"], 1):
    hour = c["name"].split(".")[1][:2]
    dest = OUT / "videos" / c["date"] / hour / f"{c['name']}.r13.avi"
    meva.download(c["url"], dest, c["bytes"])
    add(dest, c["url"], "video")
    if i % 10 == 0:
        print(f"{i}/{len(sel['clips'])} clips downloaded, {sum(f['bytes'] for f in files) / 1e9:.1f} GB")

# Metadata, camera models and the licence.
for name, rel in [("clip-table.txt", "metadata/meva-clip-camera-and-time-table.txt"),
                  ("camera-daily-status.txt", "metadata/meva-camera-daily-status.txt"),
                  ("LICENSE.txt", "LICENSE")]:
    dest = OUT / "metadata" / name
    meva.download(f"{REPO}/{rel}", dest)
    add(dest, f"{REPO}/{rel}", "metadata")
for krtd in sorted({c["krtd"] for c in sel["clips"] if c["krtd"]}):
    url = f"{REPO}/metadata/camera-models/krtd/{krtd}"
    dest = OUT / "camera_models" / krtd
    meva.download(url, dest)
    add(dest, url, "camera_model")

# Activity annotations (Kitware evaluation level, KPF): activities, object types and boxes per clip.
paths = meva.annotation_paths({c["date"] for c in sel["clips"]}, CACHE)
for c in sel["clips"]:
    for part in ("activities", "types", "geom"):
        rel = paths[f"{c['name']}.{part}.yml"]
        dest = OUT / "annotations" / c["date"] / f"{c['name']}.{part}.yml"
        meva.download(f"{REPO}/{rel}", dest)
        add(dest, f"{REPO}/{rel}", f"annotation_{part}")

# GPS logs of the selected five-minute slots (UTC timestamps; MEVA file names are local time, UTC-4).
gps_zip = zipfile.ZipFile(io.BytesIO(meva.fetch("gps_zip", CACHE)))
wanted = set(sel["gps_slots"])
for n in gps_zip.namelist():
    slot = Path(n).name.replace(".gpx", "")
    if slot in wanted:
        dest = OUT / "gps" / f"{slot}.gpx"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(gps_zip.read(n))
        add(dest, meva.SOURCES["gps_zip"] + "#" + n, "gps")

# MEVID annotations and the site model (coarse 3D model and the aerial base layer used as the site map).
for url, dest, kind in [(meva.SOURCES["mevid_annotations"], OUT / "mevid" / "mevid-v1-annotation-data.zip", "mevid"),
                        (meva.SOURCES["mevid_urls"], OUT / "mevid" / "mevid-v1-video-URLS.txt", "mevid"),
                        (f"{BUCKET}/mutc-3d-model/mutc_coarse.ply", OUT / "site_model" / "mutc_coarse.ply", "site_model"),
                        (f"{BUCKET}/mutc-3d-model/base_layer.tif", OUT / "site_model" / "base_layer.tif", "site_map"),
                        (f"{BUCKET}/mutc-3d-model/README.txt", OUT / "site_model" / "README.txt", "site_model")]:
    meva.download(url, dest)
    add(dest, url, kind)

manifest = {
    "dataset": "parallax-meva-site-a",
    "site_id": "meva_a",
    "data_class": "public",
    "licence": meva.LICENCE,
    "selection_seed": RULES["seed"],
    "rules": RULES,
    "selection": {k: sel[k] for k in ("windows", "cameras", "gps_slots")},
    "clips": [c["name"] for c in sel["clips"]],
    "files": files,
    "total_bytes": sum(f["bytes"] for f in files),
    "built_seconds": round(time.time() - started),
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"site A: {len(files)} files, {manifest['total_bytes'] / 1e9:.2f} GB in {manifest['built_seconds'] / 60:.0f} min; manifest written")
