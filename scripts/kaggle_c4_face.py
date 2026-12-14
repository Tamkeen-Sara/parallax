"""C4: reproduce the face channel's published number on LFW, on a Kaggle CPU.

The face channel of Module 2 (``parallax.perception.channels.FaceChannel``) finds faces with YuNet
and embeds them with SFace, both from the OpenCV model zoo (Apache-2.0, recorded in
``docs/LICENCES.md``). The zoo publishes SFace at 99.40 percent accuracy on LFW. This script runs the
same two models on LFW's standard verification protocol (View 2: 6,000 pairs in ten folds; the
threshold is chosen on nine folds and accuracy measured on the tenth) and writes ``c4_face_lfw.json``.

Protocol differences, recorded in the output: the Kaggle copy of LFW (``jessicali9530/lfw-dataset``)
holds the deep funneled images, and faces are found by YuNet on each image rather than read from the
zoo's precomputed boxes. An image where YuNet finds no face is embedded from its centre crop, and
the count of such images is reported.

LFW is a public research dataset; nothing from campus footage is involved.

    python scripts/kaggle_c4_face.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CELL = r'''import csv, glob, json, os, time, urllib.request
from pathlib import Path
import numpy as np, cv2

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
models = Path("/kaggle/working/models"); models.mkdir(exist_ok=True)
paths = {}
for name, rel in (("yunet", "face_detection_yunet/face_detection_yunet_2023mar.onnx"), ("sface", "face_recognition_sface/face_recognition_sface_2021dec.onnx")):
    dest = models / Path(rel).name
    if not dest.exists():
        urllib.request.urlretrieve(f"{ZOO}/{rel}", dest)
    assert dest.stat().st_size > 50_000, f"{dest} is not a model"
    paths[name] = str(dest)
print("opencv", cv2.__version__, {k: os.path.getsize(v) for k, v in paths.items()})

pairs_csv = next(iter(glob.glob("/kaggle/input/**/pairs.csv", recursive=True)))
img_root = Path(next(iter(glob.glob("/kaggle/input/**/lfw-deepfunneled/lfw-deepfunneled", recursive=True))))
rows = []
with open(pairs_csv, newline="") as fh:
    for r in list(csv.reader(fh))[1:]:
        r = [x for x in r if x.strip()]
        if len(r) == 3:
            rows.append((r[0], int(r[1]), r[0], int(r[2]), 1))
        elif len(r) == 4:
            rows.append((r[0], int(r[1]), r[2], int(r[3]), 0))
assert len(rows) == 6000, len(rows)
# pairs.txt order: ten folds of 300 matched then 300 mismatched pairs.
folds = np.repeat(np.arange(10), 600)

det = cv2.FaceDetectorYN.create(paths["yunet"], "", (250, 250), 0.6, 0.3, 50)
rec = cv2.FaceRecognizerSF.create(paths["sface"], "")
cache, no_face = {}, []

def embed(name, num):
    key = (name, num)
    if key in cache:
        return cache[key]
    img = cv2.imread(str(img_root / name / f"{name}_{num:04d}.jpg"))
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is not None and len(faces):
        # LFW centres the named person; the face nearest the centre is theirs.
        c = np.array([w / 2, h / 2])
        f = min(faces, key=lambda r: np.linalg.norm(r[:2] + r[2:4] / 2 - c))
        crop = rec.alignCrop(img, f)
    else:
        no_face.append(f"{name}_{num:04d}")
        crop = cv2.resize(img[h // 2 - 70:h // 2 + 70, w // 2 - 70:w // 2 + 70], (112, 112))
    v = rec.feature(crop).reshape(-1).astype(np.float32)
    cache[key] = v / np.linalg.norm(v)
    return cache[key]

t0 = time.time()
sims = np.array([float(embed(a, i) @ embed(b, j)) for a, i, b, j, _ in rows])
same = np.array([s for *_, s in rows])
print(f"{len(cache)} images embedded in {time.time() - t0:.0f} s, {len(no_face)} without a detected face")

def best_threshold(s, y):
    cand = np.unique(s)
    acc = [((s >= t) == y).mean() for t in cand]
    return float(cand[int(np.argmax(acc))])

accs, ths = [], []
for k in range(10):
    tr, te = folds != k, folds == k
    t = best_threshold(sims[tr], same[tr])
    ths.append(t)
    accs.append(float(((sims[te] >= t) == same[te]).mean()))
out = {
    "benchmark": "LFW View 2, 6,000 pairs, 10-fold cross validation",
    "detector": "YuNet face_detection_yunet_2023mar.onnx", "recognizer": "SFace face_recognition_sface_2021dec.onnx",
    "accuracy_mean": round(float(np.mean(accs)), 4), "accuracy_std": round(float(np.std(accs)), 4),
    "fold_accuracies": [round(a, 4) for a in accs], "thresholds": [round(t, 4) for t in ths],
    "paper_accuracy": 0.9940, "paper_source": "OpenCV model zoo, face_recognition_sface README",
    "images": len(cache), "images_without_detected_face": len(no_face), "no_face_examples": no_face[:20],
    "genuine_mean": round(float(sims[same == 1].mean()), 4), "impostor_mean": round(float(sims[same == 0].mean()), 4),
    "protocol_notes": ["deep funneled LFW images from the Kaggle copy jessicali9530/lfw-dataset",
                       "faces found by YuNet on each image, the one nearest the centre kept; the zoo evaluation uses precomputed boxes",
                       "an image without a detected face is embedded from its centre crop"],
}
Path("/kaggle/working/c4_face_lfw.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ("accuracy_mean", "accuracy_std", "images_without_detected_face", "genuine_mean", "impostor_mean")}))
'''


def notebook() -> dict:
    return {
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [{"cell_type": "code", "execution_count": None, "id": "c4-face", "metadata": {}, "outputs": [], "source": CELL}],
    }


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lfw", default="jessicali9530/lfw-dataset")
    ap.add_argument("--slug", default="tamkeensara/c4-face-lfw")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)
    work = Path("runs/kaggle") / a.slug.split("/")[-1]
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / f"{a.slug.split('/')[-1]}.ipynb"
    nb_path.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    print(f"notebook {nb_path}")
    if a.no_wait:
        return 0
    rec = kr.run_notebook(nb_path, datasets=[a.lfw], gpu=False, internet=True, out=work, slug=a.slug,
                          file_pattern=r"\.json$|\.log$", on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
