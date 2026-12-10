"""C7, research row: the authors' own attribute based VAD code on CUHK Avenue, on a Kaggle CPU.

Reiss and Hoshen publish their code (github.com/talreiss/Accurate-Interpretable-VAD) under the Hebrew
University's research only licence, and their precomputed Avenue representations on Google Drive. The
code is tagged ``research`` in ``docs/LICENCES.md`` and is never copied into this repository: the
Kaggle kernel clones it and runs it as a separate program, the way the licence rule treats any
research only component.

The kernel prepares what the authors' download script would: the Avenue test frames as JPEG files,
cut from the official test videos, and ``data/avenue/avenue.mat`` with one frame label vector per test
video, built from the official pixel masks (a frame is abnormal when its mask marks any pixel). Their
code calls faiss on a GPU; the kernel switches those calls to the CPU build, which gives the same
exact nearest neighbours. It then runs their ``score_calibration.py`` and ``evaluate.py --sigma 3``,
the settings their README gives for Avenue, and keeps the printed micro and macro AUC.

The layout of the Drive folder is not documented, so the kernel prints the downloaded tree first.

Avenue is a public research dataset; nothing from campus footage is involved.

    python scripts/kaggle_c7_avenue_authors.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CELL = r'''import glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, cv2
from scipy.io import loadmat, savemat

T0 = time.time()
def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)
def sh(cmd, cwd=None):
    log(f"$ {cmd}")
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-4000:], flush=True)
    return r

sh(f"{sys.executable} -m pip install -q gdown faiss-cpu")
W = Path("/kaggle/working/vad")
if not W.exists():
    sh(f"git clone --depth 1 https://github.com/talreiss/Accurate-Interpretable-VAD {W}")
commit = sh("git rev-parse HEAD", cwd=W).stdout.strip()

# The authors' precomputed representations.
dl = Path("/kaggle/working/drive")
sh(f"gdown --folder https://drive.google.com/drive/folders/1vSMpDb5jIyc2tNJaYVphguUlFcwPayms -O {dl} --remaining-ok")
tree = sorted(str(p.relative_to(dl)) + f"  {p.stat().st_size}" for p in dl.rglob("*") if p.is_file())
print("\n".join(tree), flush=True)

# Place every downloaded Avenue file where the scripts look: extracted_features/avenue/... for
# features, data/avenue/... for clip lengths. Paths inside the Drive folder are kept below 'avenue'.
placed = []
for p in dl.rglob("*"):
    if not p.is_file():
        continue
    parts = [x.lower() for x in p.relative_to(dl).parts]
    if "avenue" not in parts:
        continue
    rel = Path(*p.relative_to(dl).parts[parts.index("avenue") + 1:])
    if "clip_lengths" in p.name:
        dest = W / "data" / "avenue" / p.name
    else:
        dest = W / "extracted_features" / "avenue" / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(p, dest); placed.append(str(dest.relative_to(W)))
log(f"placed {len(placed)} files: {placed}")

# Test frames and frame labels from the official Avenue release.
avenue = Path(next(iter(glob.glob("/kaggle/input/**/Avenue Dataset", recursive=True))))
masks = Path(next(iter(glob.glob("/kaggle/input/**/testing_label_mask", recursive=True))))
labels, lengths = {}, []
for v in sorted((avenue / "testing_videos").glob("*.avi")):
    out = W / "data" / "avenue" / "testing" / "frames" / v.stem
    (W / "data" / "avenue" / "testing" / "flows" / v.stem).mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(v)); n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        cv2.imwrite(str(out / f"{n:04d}.jpg"), f); n += 1
    cap.release()
    vol = loadmat(str(masks / f"{int(v.stem)}_label.mat"))["volLabel"][0]
    lab = np.array([np.asarray(m).any() for m in vol], dtype=np.uint8)
    if len(lab) != n:
        log(f"video {v.stem}: {len(lab)} labels for {n} frames")
    labels[v.stem] = lab[None, :n]; lengths.append(n)
savemat(str(W / "data" / "avenue" / "avenue.mat"), labels)
# Their scripts slice per video by cumulative frame counts (data/count_frames.py), which the Drive
# folder does not hold; they are written here from the official videos, in sorted video order.
train_lengths = []
for v in sorted((avenue / "training_videos").glob("*.avi")):
    cap = cv2.VideoCapture(str(v)); n = 0
    while cap.grab():
        n += 1
    cap.release(); train_lengths.append(n)
np.save(W / "data" / "avenue" / "train_clip_lengths.npy", np.cumsum(train_lengths))
np.save(W / "data" / "avenue" / "test_clip_lengths.npy", np.cumsum(lengths))
# Their features hold one entry per frame of their own frame extraction; the counts must agree.
feature_frames = {}
for split in ("train", "test"):
    for name in ("velocity", "deep_features", "pose"):
        f = W / "extracted_features" / "avenue" / split / f"{name}.npy"
        if f.exists():
            feature_frames[f"{split}/{name}"] = int(len(np.load(f, allow_pickle=True)))
frame_counts = {"train": int(sum(train_lengths)), "test": int(sum(lengths))}
log(f"frames {frame_counts}, feature entries {feature_frames}")
log(f"{len(lengths)} test videos, {sum(lengths)} frames, {int(sum(l.sum() for l in labels.values()))} abnormal")

# Their faiss calls ask for a GPU; the CPU index gives the same exact neighbours.
for name in ("evaluate.py", "score_calibration.py"):
    p = W / name; s = p.read_text()
    s = re.sub(r"faiss\.index_cpu_to_gpu\(\s*\w+\s*,\s*0\s*,\s*(\w+)\s*\)", r"\1", s)
    s = re.sub(r"^(\s*)(\w+)\s*=\s*faiss\.StandardGpuResources\(\)", r"\1\2 = None", s, flags=re.M)
    p.write_text(s)

r1 = sh(f"{sys.executable} score_calibration.py --dataset_name avenue", cwd=W)
r2 = sh(f"{sys.executable} evaluate.py --dataset_name avenue --sigma 3", cwd=W)
text = r2.stdout
micro = re.search(r"Micro AUC:\s*([0-9.]+)", text); macro = re.search(r"Macro AUC:\s*([0-9.]+)", text)
result = {
    "benchmark": "CUHK Avenue, 21 test videos, frame level AUROC",
    "method": "attribute based VAD, the authors' code and precomputed representations (research licence, run as a separate program)",
    "repository_commit": commit, "sigma": 3,
    "micro": float(micro.group(1)) / 100 if micro else None, "macro": float(macro.group(1)) / 100 if macro else None,
    "paper": {"micro": 0.937, "macro": 0.963, "source": "arXiv 2212.00789 v2, Table 2"},
    "test_frames": sum(lengths), "abnormal_frames": int(sum(l.sum() for l in labels.values())),
    "downloaded_files": tree, "calibration_ok": r1.returncode == 0, "evaluate_ok": r2.returncode == 0,
    "frame_counts": frame_counts, "feature_entries": feature_frames,
    "calibration_output": (r1.stdout[-1500:] + r1.stderr[-2500:]), "evaluate_output": (r2.stdout[-2000:] + r2.stderr[-2500:]),
    "minutes": round((time.time() - T0) / 60, 1),
}
Path("/kaggle/working/c7_avenue_authors.json").write_text(json.dumps(result, indent=2))
# Only the result file leaves Kaggle; the features, frames and clone stay behind.
shutil.rmtree(dl, ignore_errors=True); shutil.rmtree(W, ignore_errors=True)
print(json.dumps({k: result[k] for k in ("micro", "macro", "calibration_ok", "evaluate_ok")}))
'''


def notebook() -> dict:
    return {
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [{"cell_type": "code", "execution_count": None, "id": "c7-authors", "metadata": {}, "outputs": [], "source": CELL}],
    }


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--avenue", default="tamkeensara/cuhk-avenue")
    ap.add_argument("--slug", default="tamkeensara/c7-avenue-authors")
    a = ap.parse_args(argv)
    work = Path("runs/kaggle") / a.slug.split("/")[-1]
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / f"{a.slug.split('/')[-1]}.ipynb"
    nb_path.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    print(f"notebook {nb_path}")
    rec = kr.run_notebook(nb_path, datasets=[a.avenue], gpu=False, internet=True, out=work, slug=a.slug,
                          file_pattern=r"\.json$|\.log$", on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
