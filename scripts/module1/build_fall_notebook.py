"""Build notebooks/kaggle/parallax_m1_fall.ipynb, the reproducible Kaggle notebook for the fall model.

The notebook is a trimmed copy of Sana's parallax-version-2.ipynb. It keeps only what the fall
classifier needs (setup, configuration, shared utilities, Part C.1 and Part C.1b) and ends with the
Parallax export cell, so a run on Kaggle writes ``bundle_anomaly_fall.zip``.

Two things differ from her notebook, both on purpose:

* Pose comes from rtmlib (Apache-2.0): a YOLOX-m person detector and RTMPose-m (body7, COCO-17),
  the same pose model the live platform runs. Her notebook used YOLO11-pose, which is AGPL and
  cannot ship in the product.
* Frames are subsampled so that poses arrive at about five per second, the rate at which the live
  platform samples frames. The stride is chosen per video from its frame rate (5 for Le2i at
  25 fps, 6 for UR Fall at 30 fps).

The window features are imported from ``parallax.modules.anomaly.recipes.pose_window_v3``, the
same file the bundle carries as ``features.py``, so training and serving cannot drift apart.

Run from the repository root::

    python scripts/module1/build_fall_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NB_PATH = REPO / "notebooks" / "kaggle" / "parallax_m1_fall.ipynb"
EXPORT_CELL = REPO / "notebooks" / "kaggle" / "export_cell_module1.py"

INTRO = """# Parallax Module 1: fall classifier on RTMPose keypoints

This notebook trains the Tier 2 fall model of Parallax Module 1 and writes it as a Parallax bundle (`bundle_anomaly_fall.zip`). It is a trimmed copy of `parallax-version-2.ipynb` by Sana Khan Khitran: only the setup, the configuration, the shared utilities, Part C.1 (fall detection from pose geometry) and Part C.1b (the deployment model with the persistence rule) are kept, followed by the Parallax export cell.

Two changes separate it from the original.

1. **Pose model.** YOLO11-pose is replaced by rtmlib (Apache-2.0): a YOLOX-m person detector followed by RTMPose-m (body7, COCO-17). This is the pose model the live platform runs, and it keeps the product free of AGPL code. Keypoints keep the same format: pixel x, pixel y and a confidence per joint.
2. **Pose rate.** Frames are subsampled so that poses arrive at about five per second, which is the rate at which the live platform samples frames. The original used every second frame (12.5 poses per second on Le2i).

The window features are imported from the Parallax package (`pose_window_v3`), the same file that travels inside the bundle as `features.py`, so the features computed here and at serving time are identical.

**Inputs to attach:** `tuyenldvn/falldataset-imvia` (Le2i), `shahliza27/ur-fall-detection-dataset` (UR Fall, camera 0 RGB frames) and the private `tamkeensara/parallax-code` (the Parallax wheel). Internet must be on, because it downloads the rtmlib ONNX models. A GPU is optional: on a CPU session the run takes a few hours and does not use the GPU quota.

**Protocol (unchanged from the original).** The Coffee rooms of Le2i are the training rooms and the Home rooms are never seen during training. The Coffee-room model takes its threshold from grouped out-of-fold predictions and is tested on the Home rooms and, as a cross-dataset test, on UR Fall. The deployment model adds the UR Fall everyday-activity sequences as negatives, chooses its threshold by five-fold cross-validation at the video level with the persistence rule, and is tested on the Home rooms."""

SETUP = '''# rtmlib is installed without its dependencies because Kaggle already provides OpenCV and its
# requirements would add a second OpenCV build. On a GPU session onnxruntime-gpu runs both ONNX
# models; it is pinned to a release built for CUDA 12, because Kaggle's image has CUDA 12.8 and
# cuDNN 9 and the newest releases need CUDA 13. On a CPU session the plain onnxruntime is used.
# scikit-learn is pinned to the version the Parallax workstation runs, so the exported pickle
# loads there without a version mismatch. The Parallax wheel comes from the attached private
# dataset and is installed without dependencies, because only its feature recipe and the bundle
# writer are needed here and both use NumPy and the standard library only.
import glob
import shutil
import subprocess
import sys

RTMLIB_VERSION = "0.0.16"
SKLEARN_VERSION = "1.9.1"
ONNXRUNTIME_GPU_VERSION = "1.23.2"


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


pip("--no-deps", f"rtmlib=={RTMLIB_VERSION}")
pip(f"scikit-learn=={SKLEARN_VERSION}")
GPU_SESSION = shutil.which("nvidia-smi") is not None
if GPU_SESSION:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"], check=False)
    pip(f"onnxruntime-gpu=={ONNXRUNTIME_GPU_VERSION}")
else:
    pip("onnxruntime")
print("GPU session:", GPU_SESSION)
_wheels = sorted(glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))
if not _wheels:
    raise RuntimeError("Attach the private dataset tamkeensara/parallax-code, which holds the Parallax wheel.")
pip("--no-deps", "--force-reinstall", _wheels[-1])
print("installed:", _wheels[-1])'''

IMPORTS = '''import json
import math
import os
import random
import re
import subprocess
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve, roc_auc_score

from parallax.modules.anomaly.recipes.pose_window_v3 import frame_geometry, window_features

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
random.seed(42)
np.random.seed(42)
print("scikit-learn", sklearn.__version__, "| numpy", np.__version__, "| opencv", cv2.__version__)
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
except FileNotFoundError:
    print("no GPU visible (nvidia-smi not found)")'''

CONFIG_MD = """## 1. Configuration

Every dataset path is found by its Kaggle slug under either input layout (`/kaggle/input/<name>` or `/kaggle/input/datasets/<owner>/<name>`), and otherwise by a marker folder."""

CONFIG = '''KAGGLE_INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()


def find_dataset(slug, marker):
    """The folder of an attached dataset, found by slug, or by a marker folder inside /kaggle/input."""
    owner, name = slug.split("/")
    for p in (KAGGLE_INPUT / "datasets" / owner / name, KAGGLE_INPUT / name):
        if p.exists():
            return p
    if KAGGLE_INPUT.exists():
        for hit in KAGGLE_INPUT.rglob(marker):
            return hit.parent
    return None


RTMLIB_HUB = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
CFG = {
    # Datasets.
    "le2i_root": find_dataset("tuyenldvn/falldataset-imvia", "Coffee_room_01"),
    "ur_fall_root": find_dataset("shahliza27/ur-fall-detection-dataset", "UR_fall_detection_dataset_cam0_rgb"),

    # Pose: rtmlib's "balanced" pair, the same RTMPose model as the live platform.
    "det_model": RTMLIB_HUB + "yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
    "det_input_size": (640, 640),  # fixed by the exported ONNX graph
    "det_score_thr": 0.3,
    "pose_model": RTMLIB_HUB + "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
    "pose_input_size": (192, 256),
    "pose_fps": 5.0,

    # Part C: falls (unchanged from parallax-version-2).
    "fall_span_sec": 2.0,
    "fall_stride_sec": 0.5,
    "fall_min_overlap": 0.3,
    "le2i_train_scenes": ["Coffee_room_01", "Coffee_room_02"],
    "le2i_test_scenes": ["Home_01", "Home_02"],
    "persist": 2,
    "ur_pos_windows": 2,

    # Output.
    "cache": str(WORK / "m1_cache"),
    "out": str(WORK / "m1_results"),
}
for k in ("cache", "out"):
    Path(CFG[k]).mkdir(parents=True, exist_ok=True)
for k in ("le2i_root", "ur_fall_root"):
    print(f"{k:13s} {CFG[k]}")
    if CFG[k] is None:
        raise RuntimeError(f"{k}: dataset not attached")
RESULTS = {}'''

UTILS_MD = """## 2. Shared utilities

Video frames are decoded by an `ffmpeg` pipe, as in the original notebook. The decoder drops the audio stream, which is what broke OpenCV on some Le2i files, and keeps only every `every`-th frame. `pose_stride` turns a video's frame rate into that stride so that poses arrive at about `pose_fps` per second."""

UTILS = '''def ffprobe_meta(path):
    """Returns (width, height, fps, n_frames_or_0), or None when the file cannot be probed or reports
    an implausible size."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height,r_frame_rate,nb_frames", "-of", "json", str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        info = json.loads(out.stdout)["streams"][0]
        w, h = int(info["width"]), int(info["height"])
        num, den = info.get("r_frame_rate", "25/1").split("/")
        fps = float(num) / float(den) if float(den) else 25.0
        if not (0 < fps < 240):
            fps = 25.0
        n = int(info.get("nb_frames") or 0) if str(info.get("nb_frames", "0")).isdigit() else 0
    except Exception:
        return None
    if not (16 <= w <= 4096 and 16 <= h <= 4096):
        return None
    return w, h, fps, n


def iter_frames(path, every=1):
    """Yields (frame_index, rgb_uint8) from a video through an ffmpeg subprocess, keeping one frame in
    every `every` frames. A broken file can only kill ffmpeg, never the kernel."""
    meta = ffprobe_meta(path)
    if meta is None:
        print(f"  [skip] cannot read video: {path}")
        return
    w, h, _, _ = meta
    filters = [f"select=not(mod(n\\\\,{every}))"] if every > 1 else []
    filters.append(f"scale={w}:{h}")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-an", "-vf", ",".join(filters)]
    if every > 1:
        cmd += ["-vsync", "0"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**7)
    nbytes = w * h * 3
    k = 0
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield k * every, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            k += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def iter_image_folder(folder, every=1):
    """Yields (frame_index, rgb_uint8) from a folder of image frames sorted by name."""
    files = sorted(list(Path(folder).glob("*.png")) + list(Path(folder).glob("*.jpg")))
    for i in range(0, len(files), every):
        img = cv2.imread(str(files[i]))
        if img is not None:
            yield i, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def pose_stride(fps):
    """Original frames between two pose frames, so that poses arrive at about CFG["pose_fps"] per second."""
    return max(1, int(round(fps / CFG["pose_fps"])))


def safe_auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def persist(p, k):
    """q[i] = min(p[i:i+k]). The sequence alerts only where k consecutive windows exceed the threshold."""
    p = np.asarray(p, np.float64)
    if len(p) == 0:
        return p
    if len(p) < k:
        return np.array([p.min()])
    return np.min(np.stack([p[j:len(p) - k + 1 + j] for j in range(k)]), axis=0)


def persist_score(p, k):
    q = persist(p, k)
    return float(q.max()) if len(q) else 0.0


def best_f1_threshold(y, s):
    """Threshold that maximises F1 on (y, s). Only ever called on training or validation data."""
    y, s = np.asarray(y), np.asarray(s)
    if y.sum() == 0 or y.sum() == len(y):
        return float(np.percentile(s, 99)), float("nan")
    pr, rc, th = precision_recall_curve(y, s)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    j = int(np.argmax(f1[:-1]))
    return float(th[j]), float(f1[j])


def binary_report(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    hit = s >= thr
    return {"auc": safe_auc(y, s), "threshold": float(thr), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
            "recall": float(hit[y == 1].mean()) if (y == 1).any() else float("nan"),
            "precision": float(y[hit].mean()) if hit.any() else float("nan"),
            "false_alarm_rate": float(hit[y == 0].mean()) if (y == 0).any() else float("nan"),
            "accuracy": float((hit == (y == 1)).mean()) if len(y) else float("nan")}'''

POSE_MD = """## 3. Pose models

rtmlib downloads both ONNX models on first use. The notebook runs on a CPU session by default, which does not use the account's GPU quota; pose for both datasets then takes a few hours, and the speed check below prints the rate. On a GPU session ONNX Runtime is asked for the CUDA provider, and importing PyTorch first loads the CUDA and cuDNN libraries that Kaggle ships with it. If a GPU is visible but the CUDA provider cannot load, the session would silently fall back to the CPU, so the cell stops with an error instead. rtmlib expects BGR images, as OpenCV reads them, so frames are flipped from RGB before each call."""

POSE = '''import shutil

GPU_SESSION = shutil.which("nvidia-smi") is not None
POSE_DEVICE = "cuda" if GPU_SESSION else "cpu"
if GPU_SESSION:
    try:
        import torch  # loads the CUDA and cuDNN libraries for ONNX Runtime

        print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version())
    except ImportError:
        pass
import onnxruntime as ort

if GPU_SESSION:
    try:
        ort.preload_dlls()
    except Exception as e:
        print("onnxruntime.preload_dlls is not available or failed:", repr(e))
print("onnxruntime", ort.__version__, "available providers:", ort.get_available_providers())
from rtmlib import RTMPose, YOLOX

det_model = YOLOX(CFG["det_model"], model_input_size=CFG["det_input_size"], score_thr=CFG["det_score_thr"], backend="onnxruntime", device=POSE_DEVICE)
pose_model = RTMPose(CFG["pose_model"], model_input_size=CFG["pose_input_size"], backend="onnxruntime", device=POSE_DEVICE)
POSE_PROVIDERS = {"det": det_model.session.get_providers(), "pose": pose_model.session.get_providers()}
print("ONNX Runtime providers:", POSE_PROVIDERS)
if GPU_SESSION and "CUDAExecutionProvider" not in POSE_PROVIDERS["det"]:
    raise RuntimeError("A GPU is visible but the CUDA provider of ONNX Runtime did not load, so pose would run on the CPU. "
                       "Read the onnxruntime messages above, or turn the GPU off to run on the CPU on purpose.")
print("CPU cores:", os.cpu_count())

_probe = np.zeros((480, 640, 3), np.uint8)
t0 = time.time()
for _ in range(5):
    det_model(_probe)
    pose_model(_probe, bboxes=[[200, 100, 400, 460]])
print(f"pose speed check: {(time.time() - t0) / 5 * 1000:.0f} ms per frame (detector plus one person)")'''

C1_MD = """---
# PART C. Level 2: fall detection

### C.1 Fall detection from pose geometry

A person's skeleton is summarised by quantities that do not depend on the room: torso angle from vertical, box width over height, head height above the hips relative to body height, hip height in the frame and box height in the frame. A gradient-boosted classifier is trained on window statistics of these signals. The per-frame signals and the 33 window statistics come from `pose_window_v3` in the Parallax package, which is the exact port of the original notebook's `frame_geometry` and `window_features`.

**Protocol.** Train on the Coffee rooms and test on the Home rooms, which are never seen during training. The threshold is chosen on out-of-fold predictions from the training rooms (grouped by video) by maximum F1, then frozen. UR Fall, a different lab and camera, is a second, cross-dataset test."""

C1_FUNCS = '''def parse_le2i_annotation(txt_path):
    try:
        lines = [l.strip() for l in open(txt_path) if l.strip()]
        a, b = int(lines[0]), int(lines[1])
        return (a, b) if a > 0 and b > a else None
    except Exception:
        return None


def le2i_videos(root, scenes):
    out = []
    for v in sorted(list(Path(root).rglob("*.avi")) + list(Path(root).rglob("*.mp4"))):
        scene = next((s for s in scenes if s in v.parts), None)
        if scene is None or "annotation" in str(v).lower():
            continue
        ann = None
        for base in (v.parent, v.parent.parent):
            dirs = [d for d in base.iterdir() if d.is_dir() and "annotation" in d.name.lower()]
            if dirs:
                digits = re.findall(r"\\d+", v.stem)
                if digits:
                    cands = list(dirs[0].glob(f"*({digits[-1]}).txt")) or list(dirs[0].glob(f"*{digits[-1]}*.txt"))
                    if cands:
                        ann = parse_le2i_annotation(cands[0])
                break
        out.append({"path": str(v), "scene": scene, "fall": ann, "key": f"{scene}/{v.stem}"})
    return out


def track_one_person(frame_iter):
    """YOLOX and RTMPose on every frame the iterator yields (already subsampled to the pose rate).
    One person is kept by nearest-centroid continuity; before the first detection the detector's
    first box, its most confident one, is taken. Returns frame indices, keypoints (T, 17, 3) as
    pixel x, pixel y and confidence, boxes (T, 4) and the frame height."""
    idxs, kps, boxes, prev, H = [], [], [], None, None
    for fi, rgb in frame_iter:
        H = rgb.shape[0]
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        k = np.full((17, 3), np.nan, np.float32)
        bx = np.full(4, np.nan, np.float32)
        det = det_model(bgr)
        b = np.asarray(det[0] if isinstance(det, tuple) else det, np.float32).reshape(-1, 4)
        if len(b):
            cen = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
            j = int(np.argmin(np.linalg.norm(cen - prev, axis=1))) if prev is not None else 0
            prev = cen[j]
            bx = b[j]
            kxy, sc = pose_model(bgr, bboxes=[bx.tolist()])
            k = np.concatenate([np.asarray(kxy)[0], np.asarray(sc)[0][:, None]], 1).astype(np.float32)
        idxs.append(fi)
        kps.append(k)
        boxes.append(bx)
    return np.array(idxs), np.array(kps, np.float32).reshape(-1, 17, 3), np.array(boxes, np.float32).reshape(-1, 4), H


def windows_for(track, fps, n_frames, fall, span_sec, stride_sec, min_overlap, fps_eff):
    """Sliding windows over one video, in original frame indices. fps_eff is the pose rate."""
    idxs, kps, boxes, H = track
    H = float(H) if H else np.nan
    geo = np.stack([frame_geometry(k, b, H) for k, b in zip(kps, boxes)]) if len(idxs) else np.zeros((0, 5))
    span, stride = int(span_sec * fps), max(int(stride_sec * fps), 1)
    X, y, starts = [], [], []
    s = 0
    while s < max(n_frames, 1):
        e = min(s + span, n_frames)
        m = (idxs >= s) & (idxs < e)
        if m.sum() >= 3:
            X.append(window_features(geo[m], fps_eff))
            pos = 0
            if fall is not None:
                ov = max(0, min(e, fall[1]) - max(s, fall[0]))
                pos = int(ov >= min_overlap * (fall[1] - fall[0]))
            y.append(pos)
            starts.append(s)
        if e >= n_frames:
            break
        s += stride
    return np.array(X).reshape(-1, 33 if not X else len(X[0])), np.array(y), np.array(starts)


pose_cache = Path(CFG["cache"]) / "fall_pose_rtm"
pose_cache.mkdir(parents=True, exist_ok=True)


def cached_track(key, frame_iter_fn):
    p = pose_cache / (key.replace("/", "__").replace(" ", "_") + ".npz")
    if p.exists():
        d = np.load(p)
        return d["idx"], d["kp"], d["box"], int(d["H"])
    idx, kp, box, H = track_one_person(frame_iter_fn())
    np.savez_compressed(p, idx=idx, kp=kp, box=box, H=H if H else 0)
    return idx, kp, box, H


def make_clf():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          class_weight="balanced", random_state=0)'''

C1_LE2I = '''from sklearn.model_selection import GroupKFold

scenes = CFG["le2i_train_scenes"] + CFG["le2i_test_scenes"]
LE2I = le2i_videos(CFG["le2i_root"], scenes)
print(f"Le2i videos: {len(LE2I)} ({sum(v['fall'] is not None for v in LE2I)} with a fall annotation)")
print({s: sum(v["scene"] == s for v in LE2I) for s in scenes})

rows, skipped, strides = [], [], set()
t0 = time.time()
for i, v in enumerate(LE2I):
    meta = ffprobe_meta(v["path"])
    if meta is None:
        skipped.append(v["key"])
        continue
    _, _, fps, n = meta
    stride = pose_stride(fps)
    strides.add((round(fps, 2), stride))
    try:
        tr = cached_track(v["key"], lambda: iter_frames(v["path"], every=stride))
        n = n or (int(tr[0].max()) + 1 if len(tr[0]) else 0)
        X, y, st = windows_for(tr, fps, n, v["fall"], CFG["fall_span_sec"], CFG["fall_stride_sec"], CFG["fall_min_overlap"], fps / stride)
    except Exception as e:
        print(f"  [skip] {v['key']}: {e!r}")
        skipped.append(v["key"])
        continue
    for j in range(len(y)):
        rows.append({"scene": v["scene"], "video": v["key"], "y": y[j], "x": X[j], "start": st[j]})
    if (i + 1) % 25 == 0:
        print(f"[{time.time() - t0:5.0f}s] {i + 1}/{len(LE2I)} videos processed")
print(f"Skipped {len(skipped)} unreadable Le2i videos; (fps, stride) pairs seen: {sorted(strides)}")
FALL = pd.DataFrame(rows)
tr_m = FALL.scene.isin(CFG["le2i_train_scenes"]).values
Xtr, ytr, gtr = np.stack(FALL.x[tr_m]), FALL.y[tr_m].values, FALL.video[tr_m].values
Xte, yte = np.stack(FALL.x[~tr_m]), FALL.y[~tr_m].values
print(f"Windows: train rooms {len(ytr)} ({ytr.sum()} fall) | unseen test rooms {len(yte)} ({yte.sum()} fall)")

oof = np.zeros(len(ytr))
for a, b in GroupKFold(5).split(Xtr, ytr, gtr):
    oof[b] = make_clf().fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])[:, 1]
pr, rc, th = precision_recall_curve(ytr, oof)
f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
FALL_THR = float(th[np.argmax(f1[:-1])])
FALL_CLF = make_clf().fit(Xtr, ytr)
pte = FALL_CLF.predict_proba(Xte)[:, 1]
hit = pte >= FALL_THR
RESULTS["fall"] = {
    "le2i_unseen_rooms_auc": safe_auc(yte, pte),
    "threshold_from_train_rooms": FALL_THR,
    "recall": float(hit[yte == 1].mean()) if (yte == 1).any() else float("nan"),
    "precision": float(yte[hit].mean()) if hit.any() else float("nan"),
    "false_positive_rate": float(hit[yte == 0].mean()),
}
print(json.dumps(RESULTS["fall"], indent=2))'''

C1_UR = '''def ur_fall_sequences(root):
    root = Path(root)
    seqs = []
    vids = [v for v in list(root.rglob("*.mp4")) + list(root.rglob("*.avi"))
            if ("fall" in v.name.lower() or "adl" in v.name.lower()) and "cam0" in v.name.lower()]
    for v in vids:
        seqs.append({"key": "ur/" + v.stem, "fall": int("fall" in v.name.lower()), "video": str(v), "folder": None})
    if not seqs:
        dirs = [d for d in root.rglob("*") if d.is_dir() and ("fall-" in d.name.lower() or "adl-" in d.name.lower())
                and "cam0" in d.name.lower() and "rgb" in d.name.lower()]
        for d in dirs:
            if any(d.glob("*.png")) or any(d.glob("*.jpg")):
                seqs.append({"key": "ur/" + d.name, "fall": int("fall" in d.name.lower()), "video": None, "folder": str(d)})
    return sorted(seqs, key=lambda s: s["key"])


def ur_windows(sq):
    """All windows of one UR Fall sequence (no frame-level labels in this copy), or None when unreadable.
    The image folders are 30 fps camera 0 RGB frames."""
    if sq["video"]:
        meta = ffprobe_meta(sq["video"])
        if meta is None:
            return None
        _, _, fps, n = meta
        stride = pose_stride(fps)
        it_fn = lambda: iter_frames(sq["video"], every=stride)
    else:
        fps = 30.0
        n = len(list(Path(sq["folder"]).glob("*.png")) + list(Path(sq["folder"]).glob("*.jpg")))
        stride = pose_stride(fps)
        it_fn = lambda: iter_image_folder(sq["folder"], every=stride)
    tr = cached_track(sq["key"], it_fn)
    n = n or (int(tr[0].max()) + 1 if len(tr[0]) else 0)
    X, _, _ = windows_for(tr, fps, n, None, CFG["fall_span_sec"], CFG["fall_stride_sec"], CFG["fall_min_overlap"], fps / stride)
    return X


UR = ur_fall_sequences(CFG["ur_fall_root"])
print(f"UR Fall sequences (cam0): {len(UR)} ({sum(s['fall'] for s in UR)} falls)")
UR_X = {}
t0 = time.time()
for sq in UR:
    try:
        X = ur_windows(sq)
    except Exception as e:
        print(f"  [skip] {sq['key']}: {e!r}")
        continue
    if X is not None and len(X):
        UR_X[sq["key"]] = X
print(f"UR Fall pose done in {time.time() - t0:.0f}s, {len(UR_X)} sequences with windows")
ur_y = np.array([sq["fall"] for sq in UR if sq["key"] in UR_X])
ur_scores = np.array([float(FALL_CLF.predict_proba(UR_X[sq["key"]])[:, 1].max()) for sq in UR if sq["key"] in UR_X])
RESULTS["fall"]["ur_fall_cross_dataset_auc"] = safe_auc(ur_y, ur_scores)
RESULTS["fall"]["ur_fall_recall"] = float((ur_scores[ur_y == 1] >= FALL_THR).mean()) if (ur_y == 1).any() else float("nan")
RESULTS["fall"]["ur_fall_false_alarm_rate"] = float((ur_scores[ur_y == 0] >= FALL_THR).mean()) if (ur_y == 0).any() else float("nan")
print({k: RESULTS["fall"][k] for k in ("ur_fall_cross_dataset_auc", "ur_fall_recall", "ur_fall_false_alarm_rate")})'''

C1B_MD = """### C.1b Deployment fall model: more varied training data and the persistence rule

The Coffee-room model transfers well to unseen rooms of the same lab but raised many false alarms on UR Fall's everyday activities in the original run. Two changes address this.

1. **More varied negatives.** UR Fall's everyday-activity sequences join the training set as negatives. UR Fall has no frame-level fall annotation in this copy, so inside each fall sequence only the two windows that the Coffee-room model scores highest are used as positives, and the other windows of that sequence are left out rather than called negative.
2. **Persistence.** An alert needs two consecutive windows above the threshold, which suppresses single-window spikes.

**Protocol.** The threshold is chosen by five-fold cross-validation over videos (Coffee rooms and UR Fall together) at the video level with the persistence rule. The Home rooms stay unseen and are the test set. The UR Fall numbers here are cross-validated, so UR Fall is no longer a cross-dataset test for this model."""

C1B = '''from sklearn.model_selection import StratifiedKFold

K = CFG["persist"]
le2i_label = {v["key"]: int(v["fall"] is not None) for v in LE2I}
FALL_VIDEOS = []
for key, grp in FALL[FALL.scene.isin(CFG["le2i_train_scenes"])].groupby("video", sort=False):
    grp = grp.sort_values("start")
    Xa = np.stack(grp.x.values)
    FALL_VIDEOS.append({"key": key, "source": "le2i", "label": le2i_label.get(key, int(grp.y.max())),
                        "X_all": Xa, "X_tr": Xa, "y_tr": grp.y.values.astype(int)})
for sq in UR:
    X = UR_X.get(sq["key"])
    if X is None:
        continue
    if sq["fall"]:
        p = FALL_CLF.predict_proba(X)[:, 1]
        top = np.sort(np.argsort(-p)[:CFG["ur_pos_windows"]])
        Xt, yt_ = X[top], np.ones(len(top), int)
    else:
        Xt, yt_ = X, np.zeros(len(X), int)
    FALL_VIDEOS.append({"key": sq["key"], "source": "ur", "label": int(sq["fall"]), "X_all": X, "X_tr": Xt, "y_tr": yt_})

labels = np.array([v["label"] for v in FALL_VIDEOS])
sources = np.array([v["source"] for v in FALL_VIDEOS])
oof = np.zeros(len(FALL_VIDEOS))
for tr_i, te_i in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(labels)), labels):
    clf = make_clf().fit(np.concatenate([FALL_VIDEOS[i]["X_tr"] for i in tr_i]),
                         np.concatenate([FALL_VIDEOS[i]["y_tr"] for i in tr_i]))
    for i in te_i:
        oof[i] = persist_score(clf.predict_proba(FALL_VIDEOS[i]["X_all"])[:, 1], K)
FALL_THR_DEPLOY, f1_dep = best_f1_threshold(labels, oof)
FALL_CLF_DEPLOY = make_clf().fit(np.concatenate([v["X_tr"] for v in FALL_VIDEOS]),
                                 np.concatenate([v["y_tr"] for v in FALL_VIDEOS]))
ur_m = sources == "ur"
ur_cv = binary_report(labels[ur_m], oof[ur_m], FALL_THR_DEPLOY)

home_y, home_keys, s_old, s_new = [], [], [], []
for key, grp in FALL[~FALL.scene.isin(CFG["le2i_train_scenes"])].groupby("video", sort=False):
    Xa = np.stack(grp.sort_values("start").x.values)
    home_keys.append(key)
    home_y.append(le2i_label.get(key, int(grp.y.max())))
    s_old.append(float(FALL_CLF.predict_proba(Xa)[:, 1].max()))
    s_new.append(persist_score(FALL_CLF_DEPLOY.predict_proba(Xa)[:, 1], K))
home_old = binary_report(home_y, s_old, FALL_THR)
home_new = binary_report(home_y, s_new, FALL_THR_DEPLOY)
win_auc_new = safe_auc(yte, FALL_CLF_DEPLOY.predict_proba(Xte)[:, 1])
RESULTS["fall_deploy"] = {"threshold": FALL_THR_DEPLOY, "cv_video_f1": f1_dep, "persist": K,
                          "train_videos": {"le2i_coffee": int((sources == "le2i").sum()), "ur_fall": int(ur_m.sum())},
                          "home_rooms_video_level_v2_model": home_old, "home_rooms_video_level_deploy_model": home_new,
                          "home_rooms_window_auc_deploy_model": win_auc_new, "ur_fall_5fold_cv": ur_cv}
print(f"Deployment fall threshold (video level, persistence {K}): {FALL_THR_DEPLOY:.3f}, cross-validated F1 {f1_dep:.3f}")
print(f"UR Fall, 5-fold CV: recall {ur_cv['recall']:.3f}, false alarms on everyday sequences {ur_cv['false_alarm_rate']:.3f} "
      f"(Coffee-room model cross-dataset: {RESULTS['fall'].get('ur_fall_false_alarm_rate', float('nan')):.3f})")
print("Unseen Home rooms, video level:")
print("  Coffee-room model, single window:", {k: round(v, 3) if isinstance(v, float) else v for k, v in home_old.items()})
print("  deploy model, persistence:       ", {k: round(v, 3) if isinstance(v, float) else v for k, v in home_new.items()})
print(f"  deploy model, window-level AUC: {win_auc_new:.4f} (Coffee-room model: {RESULTS['fall']['le2i_unseen_rooms_auc']:.4f})")'''

SAVE_MD = """### Saving the results and the window features

The results are written to `m1_results/fall_results.json`. The window features of every video are written to `m1_fall_features.npz` (numbers only, no images), so other fall models, such as the earlier YOLO11-based one, can be scored on exactly these RTMPose windows on the workstation without rerunning pose."""

SAVE = '''import importlib.metadata

RESULTS["protocol"] = {
    "pose": "rtmlib YOLOX-m (humanart) + RTMPose-m (body7, 256x192), COCO-17",
    "pose_fps": CFG["pose_fps"],
    "pose_providers": POSE_PROVIDERS,
    "features": "pose-window-v3",
    "window_seconds": CFG["fall_span_sec"],
    "window_stride_seconds": CFG["fall_stride_sec"],
    "sklearn_version": sklearn.__version__,
    "rtmlib_version": importlib.metadata.version("rtmlib"),
    "datasets": ["tuyenldvn/falldataset-imvia (Le2i)", "shahliza27/ur-fall-detection-dataset (UR Fall cam0 RGB)"],
}
with open(Path(CFG["out"]) / "fall_results.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=float)

le2i_keys = np.array(FALL.video.tolist(), dtype=str)
np.savez_compressed(
    WORK / "m1_fall_features.npz",
    le2i_X=np.stack(FALL.x.tolist()).astype(np.float32), le2i_y=np.array(FALL.y.tolist(), np.int8),
    le2i_video=le2i_keys, le2i_scene=np.array(FALL.scene.tolist(), dtype=str), le2i_start=np.array(FALL.start.tolist(), np.int64),
    le2i_video_label=np.array([le2i_label.get(k, 0) for k in le2i_keys], np.int8),
    ur_X=np.concatenate([UR_X[k] for k in sorted(UR_X)]).astype(np.float32),
    ur_seq=np.concatenate([[k] * len(UR_X[k]) for k in sorted(UR_X)]).astype(str),
    ur_label=np.concatenate([[int(next(s["fall"] for s in UR if s["key"] == k))] * len(UR_X[k]) for k in sorted(UR_X)]).astype(np.int8),
)
print(json.dumps(RESULTS, indent=2, default=float))'''

EXPORT_MD = """## Export to a Parallax bundle

The next two cells write `bundle_anomaly_fall.zip` into `/kaggle/working`. The first names what the export cell reads; the second is `notebooks/kaggle/export_cell_module1.py` unchanged. The deployment model (`FALL_CLF_DEPLOY`), its video-level threshold and the two-window persistence rule are exported, with `pose_window_v3.py` packaged as the bundle's `features.py`. Import the zip on the workstation with `parallax bundle import bundle_anomaly_fall.zip`."""

EXPORT_VARS = '''NOTEBOOK_NAME = "parallax_m1_fall"
FALL_FEATURES = "pose-window-v3"
FALL_WINDOW_SECONDS = CFG["fall_span_sec"]
FALL_METRICS = {**RESULTS["fall_deploy"], "coffee_room_model": RESULTS["fall"], "protocol": RESULTS["protocol"]}'''


def _cell(kind: str, source: str) -> dict:
    lines = source.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def build() -> dict:
    cells = [
        _cell("markdown", INTRO),
        _cell("markdown", "## 0. Setup"),
        _cell("code", SETUP),
        _cell("code", IMPORTS),
        _cell("markdown", CONFIG_MD),
        _cell("code", CONFIG),
        _cell("markdown", UTILS_MD),
        _cell("code", UTILS),
        _cell("markdown", POSE_MD),
        _cell("code", POSE),
        _cell("markdown", C1_MD),
        _cell("code", C1_FUNCS),
        _cell("code", C1_LE2I),
        _cell("code", C1_UR),
        _cell("markdown", C1B_MD),
        _cell("code", C1B),
        _cell("markdown", SAVE_MD),
        _cell("code", SAVE),
        _cell("markdown", EXPORT_MD),
        _cell("code", EXPORT_VARS),
        _cell("code", EXPORT_CELL.read_text(encoding="utf-8").rstrip("\n")),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def render() -> str:
    return json.dumps(build(), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    NB_PATH.write_text(render(), encoding="utf-8")
    print(f"wrote {NB_PATH}")
