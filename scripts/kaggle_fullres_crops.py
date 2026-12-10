"""Cut the person pictures of a public site again from its full-size recordings, on Kaggle.

The laptop replays MEVA site A from half-size display copies (proxies) of the recordings, so the
pictures it keeps of each person are small and blurred: many people are only 40 to 60 pixels tall
in a proxy. The full-size originals stay on Kaggle in the output of the ``meva-site-a`` run. This
script works in three steps.

``manifest`` reads every tracklet and its sampled boxes from the local store and chooses up to
eight frames per tracklet, spread over the stay and avoiding frames where another person's box
covers this one, plus the best of them for the main picture. Each frame becomes a recording name,
an offset in seconds into that recording and a box. Only public site data goes into it.

``run`` uploads the manifest as a private Kaggle dataset and runs a CPU notebook that reads each
original recording once, from its start to the last frame needed, cuts the boxes and zips the
pictures. Seeking is avoided because it is not frame exact for every codec.

``apply`` puts the downloaded pictures into the site's evidence folder under the same names, keeps
a copy of every picture it replaces, and records the new strip on each tracklet.

    python scripts/kaggle_fullres_crops.py manifest --site configs/sites/meva_a.yaml
    python scripts/kaggle_fullres_crops.py run --site configs/sites/meva_a.yaml
    python scripts/kaggle_fullres_crops.py apply --site configs/sites/meva_a.yaml --zip runs/kaggle/fullres-crops-meva-a/output/crops.zip
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STRIP = 8  # pictures per tracklet, as in parallax.modules.reid.module.MAX_STRIP
SAME_FRAME_S = 0.1  # boxes of two tracks closer than this in time are on the same sampled frame


def occlusion(box: list[float], others: list[list[float]]) -> float:
    """Largest share of ``box`` covered by any one of ``others``."""
    x1, y1, x2, y2 = box
    area = max(1.0, (x2 - x1) * (y2 - y1))
    worst = 0.0
    for o in others:
        ix = max(0.0, min(x2, o[2]) - max(x1, o[0]))
        iy = max(0.0, min(y2, o[3]) - max(y1, o[1]))
        worst = max(worst, ix * iy / area)
    return worst


def pick_frames(boxes: list[list[float]], occl: list[float], n: int = STRIP, max_occlusion: float = 0.25) -> tuple[list[int], int]:
    """Choose up to ``n`` sample indices spread over the stay, and the index for the main picture.

    Frames where another person covers at least ``max_occlusion`` of the box are left out unless no
    other frame exists. The main picture is the tallest clean box, since height is what a reviewer
    most needs.
    """
    if not boxes:
        return [], -1
    clean = [i for i, o in enumerate(occl) if o < max_occlusion] or list(range(len(boxes)))
    if len(clean) <= n:
        strip = clean
    else:
        step = (len(clean) - 1) / (n - 1)
        strip = sorted({clean[round(k * step)] for k in range(n)})
    best = max(clean, key=lambda i: (boxes[i][3] - boxes[i][1]) * (1.0 - occl[i]))
    return strip, best


def recording_of(recordings: list[dict[str, Any]], camera_id: str, ts: float) -> Optional[dict[str, Any]]:
    """The recording of ``camera_id`` that covers ``ts``, if any."""
    for r in recordings:
        if r["camera_id"] == camera_id and r["start_ts"] <= ts <= r["end_ts"]:
            return r
    return None


def build_manifest(site_path: str) -> dict[str, Any]:
    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.modules.reid.module import safe_ref
    from parallax.perception.video import Feed

    settings = load_settings(site_path)
    if settings.data_class != "public":
        raise SystemExit("refusing: this manifest goes to Kaggle, so the site must be data_class: public")
    ctx = Context.from_settings(settings)
    recordings = []
    for cam in settings.cameras:
        feed = Feed(cam)
        recordings.append({"camera_id": cam.camera_id, "name": Path(cam.source).stem, "start_ts": feed.start_ts,
                           "end_ts": feed.start_ts + feed.duration, "frame_size": list(cam.frame_size or [])})
        feed.close()
    tracklets = ctx.store.query("tracklet", limit=10_000_000)
    by_camera: dict[str, list[dict[str, Any]]] = {}
    for t in tracklets:
        tb = ctx.store.get("track_boxes", t["tracklet_id"])
        if tb and tb.get("ts"):
            by_camera.setdefault(t["camera_id"], []).append({"tracklet": t, "ts": np.asarray(tb["ts"], np.float64), "boxes": tb["boxes"]})
    limit = settings.reid.clean_max_occlusion
    videos: dict[str, list[dict[str, Any]]] = {}
    skipped = 0
    for tracks in by_camera.values():
        for tr in tracks:
            t = tr["tracklet"]
            occl = []
            for ts, box in zip(tr["ts"], tr["boxes"]):
                others = [o["boxes"][int(np.argmin(np.abs(o["ts"] - ts)))] for o in tracks
                          if o is not tr and o["ts"][0] - SAME_FRAME_S <= ts <= o["ts"][-1] + SAME_FRAME_S
                          and float(np.min(np.abs(o["ts"] - ts))) < SAME_FRAME_S]
                occl.append(occlusion(box, others))
            strip, best = pick_frames(tr["boxes"], occl, STRIP, limit)
            safe = safe_ref(t["tracklet_id"])
            wanted = [(f"thumbs/{safe}.jpg", best)] + [(f"thumbs/{safe}_f{k}.jpg", i) for k, i in enumerate(strip)]
            for ref, i in wanted:
                ts = float(tr["ts"][i])
                rec = recording_of(recordings, t["camera_id"], ts)
                if rec is None:
                    skipped += 1
                    continue
                videos.setdefault(rec["name"], []).append({"ref": ref, "t": round(ts - rec["start_ts"], 4), "box": [round(float(v), 1) for v in tr["boxes"][i]],
                                                           "frame_size": rec["frame_size"]})
    return {"site": settings.site, "padding": 0.05, "max_height": settings.reid.evidence_crop_height, "tracklets": len(tracklets),
            "pictures": sum(len(v) for v in videos.values()), "skipped": skipped, "videos": videos}


RUN = r'''import glob, json, os, time, zipfile
from multiprocessing import Pool
from pathlib import Path
import cv2

work = Path("/kaggle/working")
out = Path("/kaggle/tmp/crops")
out.mkdir(parents=True, exist_ok=True)
manifest = json.load(open(next(iter(glob.glob("/kaggle/input/**/crop_manifest.json", recursive=True)))))
originals = {Path(p).stem: p for p in glob.glob("/kaggle/input/**/meva_a/videos/**/*.avi", recursive=True)}
print("originals", len(originals), "| recordings in manifest", len(manifest["videos"]), "| pictures", manifest["pictures"], flush=True)
PAD, MAX_H = manifest["padding"], manifest["max_height"]

def cut(name):
    """Read one recording once, in order, and cut every box the manifest asks of it."""
    items = manifest["videos"][name]
    path = originals.get(name)
    if path is None:
        return {"name": name, "missing": True, "written": 0}
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wanted = sorted(((round(it["t"] * fps), it) for it in items), key=lambda x: x[0])
    pos, written, failed = -1, 0, 0
    for idx, it in wanted:
        while pos < idx:
            if not cap.grab():
                break
            pos += 1
        ok, frame = cap.retrieve() if pos == idx else (False, None)
        if not ok:
            failed += 1
            continue
        fw, fh = it["frame_size"] or [W, H]
        sx, sy = W / fw, H / fh  # boxes are in the site's frame size; scale if the original differs
        x1, y1, x2, y2 = it["box"]
        x1, x2, y1, y2 = x1 * sx, x2 * sx, y1 * sy, y2 * sy
        px, py = (x2 - x1) * PAD, (y2 - y1) * PAD
        x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        x2, y2 = int(min(W, x2 + px)), int(min(H, y2 + py))
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            failed += 1
            continue
        img = frame[y1:y2, x1:x2]
        if img.shape[0] > MAX_H:
            img = cv2.resize(img, (max(1, round(img.shape[1] * MAX_H / img.shape[0])), MAX_H), interpolation=cv2.INTER_AREA)
        dst = out / it["ref"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        written += 1
    cap.release()
    return {"name": name, "fps": fps, "size": [W, H], "written": written, "failed": failed}

t0 = time.time()
results = []
with Pool(os.cpu_count() or 4) as pool:
    for k, r in enumerate(pool.imap_unordered(cut, sorted(manifest["videos"])), 1):
        results.append(r)
        if k % 10 == 0:
            print(f"{k}/{len(manifest['videos'])} recordings, {round(time.time() - t0)} s", flush=True)
with zipfile.ZipFile(work / "crops.zip", "w", zipfile.ZIP_STORED) as z:
    for p in sorted(out.rglob("*.jpg")):
        z.write(p, p.relative_to(out).as_posix())
summary = {"site": manifest["site"], "pictures_asked": manifest["pictures"], "written": sum(r["written"] for r in results),
           "failed": sum(r.get("failed", 0) for r in results), "missing_recordings": [r["name"] for r in results if r.get("missing")],
           "sizes": sorted({tuple(r["size"]) for r in results if "size" in r}), "fps": sorted({r["fps"] for r in results if "fps" in r}),
           "seconds": round(time.time() - t0)}
(work / "crops_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
assert not summary["missing_recordings"], "some recordings were not found on Kaggle"'''


def notebook() -> dict:
    def cell(src: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}

    return {"cells": [cell(RUN)], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                               "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def apply_crops(site_path: str, zip_path: str) -> dict[str, Any]:
    """Put the full-size pictures in place, keeping a copy of each one replaced."""
    from parallax.core.config import load_settings
    from parallax.core.context import Context

    settings = load_settings(site_path)
    ctx = Context.from_settings(settings)
    evidence = Path(settings.store.evidence_dir).resolve()
    backup = evidence.parent / f"{evidence.name}_proxy_crops"
    strips: dict[str, list[str]] = {}
    written = 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not (name.startswith("thumbs/") and name.endswith(".jpg")) or ".." in name:
                continue
            dst = ctx.store.evidence_path(name).resolve()
            if evidence not in dst.parents:
                continue
            if dst.exists():
                keep = backup / name
                if not keep.exists():
                    keep.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst, keep)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(z.read(name))
            written += 1
            stem = Path(name).stem
            if "_f" in stem and stem.rsplit("_f", 1)[1].isdigit():
                strips.setdefault(stem.rsplit("_f", 1)[0], []).append(name)
    updated = 0
    for t in ctx.store.query("tracklet", limit=10_000_000):
        safe = t["tracklet_id"].replace(":", "_")
        new = sorted(strips.get(safe, []), key=lambda r: int(Path(r).stem.rsplit("_f", 1)[1]))
        if new and new != t.get("crop_refs"):
            t["crop_refs"] = new
            ctx.store.put("tracklet", t["tracklet_id"], t, camera_id=t["camera_id"], ts=t["start_ts"], global_id=t.get("global_id"), status=t.get("verdict"))
            updated += 1
    result = {"pictures": written, "tracklets_updated": updated, "backup": str(backup)}
    ctx.log.append("reid_crops_replaced", "reid", {"source": Path(zip_path).name, **result})
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--site", default="configs/sites/meva_a.yaml")
    m.add_argument("--out", default="runs/kaggle/fullres-crops-meva-a/manifest")
    r = sub.add_parser("run")
    r.add_argument("--site", default="configs/sites/meva_a.yaml")
    r.add_argument("--manifest-dir", default="runs/kaggle/fullres-crops-meva-a/manifest")
    r.add_argument("--dataset", default="tamkeensara/parallax-meva-a-crop-manifest")
    r.add_argument("--originals", default="tamkeensara/meva-site-a", help="the Kaggle run whose output holds the original recordings")
    r.add_argument("--out-dir", default="runs/kaggle/fullres-crops-meva-a")
    a = sub.add_parser("apply")
    a.add_argument("--site", default="configs/sites/meva_a.yaml")
    a.add_argument("--zip", required=True)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]

    if args.cmd == "manifest":
        doc = build_manifest(args.site)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "crop_manifest.json").write_text(json.dumps(doc), encoding="utf-8")
        print(json.dumps({k: v for k, v in doc.items() if k != "videos"} | {"recordings": len(doc["videos"])}))
        return 0
    if args.cmd == "apply":
        print(json.dumps(apply_crops(args.site, args.zip)))
        return 0

    from parallax.pipelines.training import kaggle as kg
    from parallax.pipelines.training import kaggle_runner as kr

    stage = Path(args.manifest_dir)
    if not (stage / "crop_manifest.json").exists():
        raise SystemExit("write the manifest first: python scripts/kaggle_fullres_crops.py manifest")
    (stage / "dataset-metadata.json").write_text(json.dumps({"title": args.dataset.split("/")[1], "id": args.dataset, "licenses": [{"name": "other"}]}, indent=2))
    cli = kg.KaggleCLI()
    try:
        cli.run("datasets", "status", args.dataset)
        print(cli.run("datasets", "version", "-p", str(stage), "-m", "crop manifest").strip())
    except kg.KaggleError:
        print(cli.run("datasets", "create", "-p", str(stage)).strip())
    work = Path(args.out_dir)
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / "fullres-crops-meva-a.ipynb"
    nb_path.write_text(json.dumps(notebook(), indent=1))
    rec = kr.run_notebook(nb_path, datasets=[args.dataset], gpu=False, kernel_sources=[args.originals], file_pattern=r"crops\.zip$|\.json$",
                          internet=False, out=work, on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
