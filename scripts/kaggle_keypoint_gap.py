"""C5 keypoint gap on CHIRLA: how much does the gait model lose on RTMPose keypoints?

The production gait bundle is OpenGait's published SkeletonGait checkpoint, trained on GREW keypoints
that came from HRNet. Parallax feeds it RTMPose keypoints. GREW itself needs a licence agreement, so
the gap is measured on public CHIRLA instead, with HRNet run on the same person boxes as the
reference for the training keypoints. This is our own measurement and is not compared with the
paper's GREW number.

The Kaggle notebook:

1. exports HRNet-W32 (COCO, 256 by 192) to ONNX. The network code is cloned at run time from the
   original HRNet repository (MIT) and the weights are OpenMMLab's published checkpoint (Apache-2.0);
   neither is copied into this repository. The ONNX output is checked against PyTorch.
2. builds the CHIRLA perception cache twice with identical settings and ground-truth boxes, once with
   ``pose: rtmpose`` and once with ``pose: heatmap_onnx`` (the exported HRNet).
3. measures the gap three ways and writes ``c5_keypoint_gap.json``:

   * the distance between the two estimators' joints on the same person in the same frame, as a
     share of the box height, per joint;
   * the keypoint shift report (``parallax.modules.reid.keypoint_shift``) of RTMPose against HRNet;
   * gait alone, appearance alone and fused cross-camera rank 1 and mAP on each cache, with
     ``scripts/module2/gait_eval.py`` (day 1 calibrates, later days are queries).

Public data only: the CHIRLA videos come from the footage dataset and the bundles from the public
bundles dataset.

    python scripts/kaggle_keypoint_gap.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.kaggle_perception_cache import INSTALL  # noqa: E402

HRNET_REPO = "https://github.com/leoxiaobin/deep-high-resolution-net.pytorch"
HRNET_WEIGHTS = [
    "https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w32_coco_256x192-c78dce93_20200708.pth",
    "https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192-81c58e40_20220909.pth",
]

EXPORT = r'''import subprocess, sys, urllib.request
import numpy as np, torch
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "yacs"], check=True)
subprocess.run(["git", "clone", "--depth", "1", HRNET_REPO, "/kaggle/tmp/hrnet"], check=True)
sys.path.insert(0, "/kaggle/tmp/hrnet/lib")
from config import cfg
from models.pose_hrnet import get_pose_net
cfg.defrost()
cfg.merge_from_file("/kaggle/tmp/hrnet/experiments/coco/hrnet/w32_256x192_adam_lr1e-3.yaml")
net = get_pose_net(cfg, is_train=False)
ckpt = None
for url in HRNET_WEIGHTS:
    try:
        urllib.request.urlretrieve(url, "/kaggle/tmp/hrnet_w32.pth")
        ckpt = torch.load("/kaggle/tmp/hrnet_w32.pth", map_location="cpu", weights_only=False)
        print("HRNet weights", url)
        break
    except Exception as e:
        print("could not use", url, e)
assert ckpt is not None, "no HRNet checkpoint could be downloaded"
state = ckpt.get("state_dict", ckpt)
mapped = {}
for k, v in state.items():
    for old, new in (("backbone.", ""), ("keypoint_head.final_layer.", "final_layer."), ("head.final_layer.", "final_layer.")):
        if k.startswith(old):
            k = new + k[len(old):]
            break
    mapped[k] = v
# Strict: every weight of the network must come from the checkpoint, or the reference is not HRNet.
net.load_state_dict(mapped, strict=True)
net.eval()
x = torch.randn(2, 3, 256, 192)
with torch.no_grad():
    ref = net(x).numpy()
export_args = dict(input_names=["input"], output_names=["heatmaps"], dynamic_axes={"input": {0: "n"}, "heatmaps": {0: "n"}}, opset_version=17)
try:
    # The classic exporter; newer PyTorch defaults to the dynamo exporter, which handles dynamic axes differently.
    torch.onnx.export(net, x[:1], HRNET_ONNX, dynamo=False, **export_args)
except TypeError:
    torch.onnx.export(net, x[:1], HRNET_ONNX, **export_args)
import onnxruntime as ort
sess = ort.InferenceSession(HRNET_ONNX, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
got = sess.run(None, {"input": x.numpy()})[0]
parity = float(np.abs(got - ref).max())
print("HRNet ONNX", ref.shape, "max abs difference from PyTorch", parity, "providers", sess.get_providers())
assert ref.shape == (2, 17, 64, 48) and parity < 1e-3'''

BUILD = r'''import glob, json, os, time
from pathlib import Path
import yaml
from parallax.core.bundle import Registry
from parallax.core.config import Settings
from parallax.perception.cache import build_cache

chirla = next((Path(p) for p in glob.glob("/kaggle/input/**/chirla", recursive=True) if os.path.isdir(p)), None)
assert chirla is not None, "the CHIRLA videos are not among the attached datasets"


def bundle_dir(component):
    """The bundle of reid/<component> in the attached public bundles dataset (Kaggle unpacks the zip).
    Only that dataset is searched: the footage dataset carries older bundles without licence tags."""
    for m in glob.glob(f"/kaggle/input/**/{BUNDLES_NAME}/**/manifest.json", recursive=True):
        man = json.loads(Path(m).read_text())
        if man.get("module") == "reid" and man.get("component") == component:
            return str(Path(m).parent)
    raise AssertionError(f"no reid/{component} bundle among the attached datasets")


reg = Registry("/kaggle/working/artifacts")
appearance = reg.import_bundle(bundle_dir("appearance"))
APPEARANCE_DIR, APPEARANCE_VERSION = reg.resolve("reid", "appearance", appearance["version"]), appearance["version"]
GAIT_DIR = bundle_dir("gait")
site = yaml.safe_load(SITE_YAML)
if "site_id" in site:
    site["site"] = site.pop("site_id")
for cam in site["cameras"]:
    cam["source"] = str(chirla / cam["source"].split("chirla/videos/", 1)[1])
missing = [c["source"] for c in site["cameras"] if not os.path.exists(c["source"])]
assert not missing, f"recordings not found on Kaggle: {missing[:3]}"
site["perception"].pop("cache", None)
site["store"] = {"url": "sqlite:////kaggle/working/p.db", "evidence_dir": "/kaggle/working/evidence", "eventlog_path": "/kaggle/working/log.jsonl", "artifacts_dir": "/kaggle/working/artifacts"}
SITE_FILE = "/kaggle/working/site.yaml"
Path(SITE_FILE).write_text(yaml.safe_dump(site))
CACHES = {}
for pose, model in (("rtmpose", None), ("heatmap_onnx", HRNET_ONNX)):
    s = json.loads(json.dumps(site))
    s["perception"].update({"pose": pose, "pose_model": model, "device": "cuda"})
    t0 = time.time()
    out = build_cache(Settings(**s), f"/kaggle/working/chirla_{pose}_cache.pkl", APPEARANCE_DIR, APPEARANCE_VERSION, log_every=2000)
    CACHES[pose] = str(out)
    print("cache", pose, round(os.path.getsize(out) / 1e6), "MB in", round(time.time() - t0), "s", flush=True)'''

MEASURE = r'''import pickle, subprocess, sys
import numpy as np
from parallax.modules.reid.keypoint_shift import reference_stats, shift_report

COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]


def people(path):
    """Keypoints per (camera, frame, box) and per track, from one cache."""
    data = pickle.load(open(path, "rb"))
    by_box, by_track = {}, {}
    for session in data["sessions"]:
        for f in session:
            for p in f["persons"]:
                k = p.get("keypoints")
                if not k:
                    continue
                k = np.asarray(k, np.float32)
                b = p["bbox"]
                box = tuple(round(float(b[c]), 1) for c in ("x1", "y1", "x2", "y2")) if isinstance(b, dict) else tuple(round(float(v), 1) for v in b)
                by_box[(f["camera_id"], f["frame_idx"], box)] = k
                by_track.setdefault((f["camera_id"], p["local_track_id"]), []).append(k)
    return by_box, [np.stack(v) for v in by_track.values() if len(v) >= 12]


rtm_box, rtm_seq = people(CACHES["rtmpose"])
hr_box, hr_seq = people(CACHES["heatmap_onnx"])
common = sorted(set(rtm_box) & set(hr_box))
dist = []
conf_rtm, conf_hr = [], []
for key in common:
    a, b = rtm_box[key], hr_box[key]
    height = max(key[2][3] - key[2][1], 1.0)
    dist.append(np.linalg.norm(a[:, :2] - b[:, :2], axis=1) / height)
    conf_rtm.append(a[:, 2])
    conf_hr.append(b[:, 2])
dist, conf_rtm, conf_hr = np.array(dist), np.array(conf_rtm), np.array(conf_hr)
joints = {name: {"median": round(float(np.median(dist[:, j])), 4), "mean": round(float(dist[:, j].mean()), 4)} for j, name in enumerate(COCO)}
shift = shift_report(reference_stats(hr_seq, "HRNet-W32 on CHIRLA, the same boxes"), rtm_seq)

gait = {}
for pose, cache in CACHES.items():
    out = f"/kaggle/working/gait_eval_{pose}.json"
    proc = subprocess.run([sys.executable, "/kaggle/working/repo/scripts/module2/gait_eval.py", "--cache", cache, "--site", SITE_FILE,
                           "--gait", GAIT_DIR, "--out", out], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout[-3000:])
    assert proc.returncode == 0, f"gait_eval failed on the {pose} cache"
    res = json.loads(Path(out).read_text())
    gait[pose] = {"tracklets_with_both": res["tracklets_with_both"], "calibration_day": res["calibration_day"], "strata": res["strata"]}

report = {
    "task": "C5 keypoint gap on CHIRLA (our own measurement, not compared with the paper's GREW number)",
    "site": site["site"], "recordings": len(site["cameras"]),
    "gait_bundle": json.loads((Path(GAIT_DIR) / "manifest.json").read_text()).get("version"),
    "appearance_bundle": APPEARANCE_VERSION,
    "reference": "HRNet-W32 COCO 256x192 (OpenMMLab checkpoint), run on the same ground-truth boxes as RTMPose",
    "matched_people": len(common),
    "joint_distance_share_of_box_height": {"all_joints_median": round(float(np.median(dist)), 4), "per_joint": joints},
    "confidence": {"rtmpose_mean": round(float(conf_rtm.mean()), 3), "hrnet_mean": round(float(conf_hr.mean()), 3),
                   "rtmpose_max": round(float(conf_rtm.max()), 3), "hrnet_max": round(float(conf_hr.max()), 3)},
    "shift_report": shift,
    "gait_eval": gait,
}
Path("/kaggle/working/c5_keypoint_gap.json").write_text(json.dumps(report, indent=1, default=str))
print(json.dumps({k: report[k] for k in ("matched_people", "confidence")}, indent=1))
print(json.dumps({p: g["strata"] for p, g in gait.items()}, indent=1))'''


def notebook(site_yaml: str, scripts: dict[str, str], bundles: str = "tamkeensara/parallax-bundles-public") -> dict:
    def cell(src: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}

    params = (f"SITE_YAML = r'''\n{site_yaml}\n'''\nHRNET_REPO = {json.dumps(HRNET_REPO)}\nHRNET_WEIGHTS = {json.dumps(HRNET_WEIGHTS)}\n"
              "HRNET_ONNX = '/kaggle/working/hrnet_w32_coco_256x192.onnx'\n"
              f"BUNDLES_NAME = {json.dumps(bundles.split('/')[-1])}\n"
              f"SCRIPTS = {json.dumps(scripts)}\n"
              "from pathlib import Path\n"
              "for rel, text in SCRIPTS.items():\n"
              "    p = Path('/kaggle/working/repo') / rel\n"
              "    p.parent.mkdir(parents=True, exist_ok=True)\n"
              "    p.write_text(text)")
    return {
        "cells": [cell(INSTALL.replace("__EXTRA_PIP__", "[]")), cell(params), cell(EXPORT), cell(BUILD), cell(MEASURE)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", default="configs/sites/chirla_long.yaml")
    ap.add_argument("--footage", default="tamkeensara/parallax-campus-footage", help="dataset with the public CHIRLA videos")
    ap.add_argument("--bundles", default="tamkeensara/parallax-bundles-public", help="dataset with the production appearance and gait bundles")
    ap.add_argument("--slug", default="tamkeensara/c5-keypoint-gap-chirla")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)

    site = yaml.safe_load(Path(a.site).read_text(encoding="utf-8"))
    if site.get("data_class", "campus") != "public":
        raise SystemExit("the keypoint gap runs on public data only; this site is not data_class: public")
    scripts = {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in ("scripts/module2/gait_eval.py", "scripts/module2/reid_lab.py")}
    work = Path("runs/kaggle") / a.slug.split("/")[-1]
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / f"{a.slug.split('/')[-1]}.ipynb"
    nb_path.write_text(json.dumps(notebook(yaml.safe_dump(site, sort_keys=False), scripts, a.bundles), indent=1), encoding="utf-8")
    print(f"notebook {nb_path}")
    if a.no_wait:
        return 0
    rec = kr.run_notebook(nb_path, datasets=[a.footage, a.bundles], gpu=True, internet=True, out=work, slug=a.slug,
                          file_pattern=r"\.json$|\.log$", on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
