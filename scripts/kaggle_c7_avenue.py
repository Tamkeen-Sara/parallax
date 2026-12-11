"""C7: a video anomaly model on CUHK Avenue, micro frame AUC, on a Kaggle GPU.

The method is the attribute based detector of Reiss and Hoshen ("An Attribute-based Method for
Video Anomaly Detection", TMLR 2025, arXiv 2212.00789), which reports 93.7 micro and 96.3 macro frame
AUROC on Avenue. It suits Tier 1 because every score can be explained: an object is unusual in its
speed and direction, in its body pose, or in its appearance.

This is a reimplementation from the paper. The authors' code is under a research only licence of
the Hebrew University (Yissum) and none of it is copied here. The paper's own components are swapped
for ones with open licences, which the paper's ablation says costs accuracy:

- Objects: torchvision Mask R-CNN ResNet-50 FPN on COCO, confidence 0.8, as in the paper.
- Optical flow: torchvision RAFT large instead of FlowNet2. The paper's ablation with RAFT gives
  85.7 micro AUC on Avenue, so that is the honest target for this run.
- Pose: torchvision keypoint R-CNN (17 COCO keypoints) instead of AlphaPose.
- Appearance: CLIP ViT-B/16 image encoder, as in the paper.

Scoring follows section 3 of the paper. Velocity is an 8 bin histogram of the mean flow magnitude
per direction inside the object box rescaled to 224 by 224, scored by a Gaussian mixture with 5
components. Pose (keypoints relative to the box) and appearance are scored by the distance to the
nearest training object, and for a training object the neighbour must come from another clip. Each
score is min-max normalised with the smallest and largest training score, the frame score is the
sum over the three features of the largest object score in the frame, and frame scores are smoothed
with a Gaussian of sigma 3 before the AUC.

Avenue is a public research dataset; nothing from campus footage is involved.

    python scripts/kaggle_c7_avenue.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CELL = r'''import glob, json, math, os, time
from pathlib import Path
import numpy as np, cv2, torch, torchvision
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

T0 = time.time()
def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)

dev = torch.device("cuda")
root = Path(next(iter(glob.glob("/kaggle/input/**/Avenue Dataset", recursive=True))))
gt_dir = Path(next(iter(glob.glob("/kaggle/input/**/testing_label_mask", recursive=True))))
train_videos = sorted((root / "training_videos").glob("*.avi"))
test_videos = sorted((root / "testing_videos").glob("*.avi"))
log(f"{len(train_videos)} training and {len(test_videos)} test videos, torch {torch.__version__}, torchvision {torchvision.__version__}")

from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
from transformers import CLIPModel

det = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1).eval().to(dev)
kpm = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1).eval().to(dev)
raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).eval().to(dev)
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval().to(dev)
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
DET_TH, KP_IOU, BATCH = 0.8, 0.5, 8

def read_frames(p):
    cap = cv2.VideoCapture(str(p)); out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out

def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)

def velocity_hist(flow, box):
    # The paper crops the flow map to the object, rescales it to 224 by 224 and keeps, for each of
    # 8 directions, the mean magnitude of the pixels moving that way.
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    crop = flow[:, max(y1, 0):max(y2, y1 + 1), max(x1, 0):max(x2, x1 + 1)]
    if crop.shape[1] < 1 or crop.shape[2] < 1:
        return np.zeros(8, np.float32)
    crop = F.interpolate(crop[None], size=(224, 224), mode="bilinear", align_corners=False)[0]
    mag = torch.sqrt(crop[0] ** 2 + crop[1] ** 2).flatten()
    ang = torch.atan2(crop[1], crop[0]).flatten()
    b = ((ang + math.pi) / (2 * math.pi) * 8).long().clamp(0, 7)
    s = torch.zeros(8, device=dev).index_add_(0, b, mag)
    n = torch.zeros(8, device=dev).index_add_(0, b, torch.ones_like(mag))
    return (s / n.clamp(min=1)).cpu().numpy().astype(np.float32)

@torch.no_grad()
def process(videos, split):
    recs = {"video": [], "frame": [], "person": [], "box": [], "vel": [], "pose": [], "deep": []}
    nframes = []
    for vi, p in enumerate(videos):
        frames = read_frames(p); nframes.append(len(frames))
        for s in range(0, len(frames), BATCH):
            idx = list(range(s, min(s + BATCH, len(frames))))
            imgs = [torch.from_numpy(frames[i]).permute(2, 0, 1).float().div(255).to(dev) for i in idx]
            dets = det(imgs); kps = kpm(imgs)
            # Flow from each frame to the next; the last frame of a video reuses the flow into it.
            nxt = [min(i + 1, len(frames) - 1) for i in idx]
            prv = [i if i + 1 < len(frames) else max(i - 1, 0) for i in idx]
            a = torch.stack([torch.from_numpy(frames[i]).permute(2, 0, 1).float() for i in prv]).to(dev) / 127.5 - 1
            b = torch.stack([torch.from_numpy(frames[i]).permute(2, 0, 1).float() for i in nxt]).to(dev) / 127.5 - 1
            flows = raft(a, b)[-1]
            crops, meta = [], []
            for j, i in enumerate(idx):
                d = dets[j]; keep = d["scores"] >= DET_TH
                boxes = d["boxes"][keep].cpu().numpy(); labels = d["labels"][keep].cpu().numpy()
                k = kps[j]; kkeep = k["scores"] >= DET_TH
                kboxes = k["boxes"][kkeep].cpu().numpy(); kpts = k["keypoints"][kkeep].cpu().numpy()
                match = iou(boxes, kboxes) if len(boxes) and len(kboxes) else np.zeros((len(boxes), 0))
                for o, (box, lab) in enumerate(zip(boxes, labels)):
                    x1, y1, x2, y2 = box
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    person = int(lab) == 1
                    pose = np.full(34, np.nan, np.float32)
                    if person and match.shape[1] and match[o].max() >= KP_IOU:
                        kp = kpts[int(match[o].argmax())][:, :2]
                        pose = np.concatenate([(kp[:, 0] - x1) / (x2 - x1), (kp[:, 1] - y1) / (y2 - y1)]).astype(np.float32)
                    recs["video"].append(vi); recs["frame"].append(i); recs["person"].append(person)
                    recs["box"].append(box.astype(np.float32)); recs["vel"].append(velocity_hist(flows[j], box)); recs["pose"].append(pose)
                    c = imgs[j][:, int(y1):int(math.ceil(y2)), int(x1):int(math.ceil(x2))]
                    crops.append(F.interpolate(c[None], size=(224, 224), mode="bicubic", align_corners=False)[0])
            if crops:
                x = (torch.stack(crops).clamp(0, 1) - CLIP_MEAN) / CLIP_STD
                with torch.autocast("cuda", dtype=torch.float16):
                    # The vision tower and its projection, which give the same embedding on every transformers version.
                    e = clip.visual_projection(clip.vision_model(pixel_values=x).pooler_output)
                recs["deep"].extend(F.normalize(e.float(), dim=1).cpu().numpy())
        log(f"{split} video {vi + 1} of {len(videos)}: {len(frames)} frames, {len(recs['video'])} objects so far")
    out = {k: np.asarray(v) for k, v in recs.items()}
    out["nframes"] = np.asarray(nframes)
    np.savez_compressed(f"/kaggle/working/c7_{split}_features.npz", **out)
    return out

tr = process(train_videos, "train")
te = process(test_videos, "test")

def nn_dist(q, qv, ref, refv, exclude_same_clip):
    q = torch.from_numpy(q).float().to(dev); ref = torch.from_numpy(ref).float().to(dev)
    refv_t = torch.from_numpy(refv).to(dev); out = []
    for s in range(0, len(q), 1024):
        d = torch.cdist(q[s:s + 1024], ref)
        if exclude_same_clip:
            d[torch.from_numpy(qv[s:s + 1024]).to(dev)[:, None] == refv_t[None, :]] = float("inf")
        out.append(d.min(1).values)
    return torch.cat(out).cpu().numpy()

scores_tr, scores_te = {}, {}
gmm = GaussianMixture(n_components=5, covariance_type="full", random_state=0).fit(tr["vel"])
scores_tr["velocity"], scores_te["velocity"] = -gmm.score_samples(tr["vel"]), -gmm.score_samples(te["vel"])
for name, key in (("pose", "pose"), ("deep", "deep")):
    mtr = ~np.isnan(tr[key]).any(1) if key == "pose" else np.ones(len(tr[key]), bool)
    mte = ~np.isnan(te[key]).any(1) if key == "pose" else np.ones(len(te[key]), bool)
    s_tr = np.full(len(tr[key]), np.nan); s_te = np.full(len(te[key]), np.nan)
    s_tr[mtr] = nn_dist(tr[key][mtr], tr["video"][mtr], tr[key][mtr], tr["video"][mtr], True)
    s_te[mte] = nn_dist(te[key][mte], te["video"][mte], tr[key][mtr], tr["video"][mtr], False)
    scores_tr[name], scores_te[name] = s_tr, s_te
log("object scores ready")

labels = []
for vi, p in enumerate(test_videos):
    vol = loadmat(str(gt_dir / f"{int(p.stem)}_label.mat"))["volLabel"][0]
    lab = np.array([np.asarray(m).any() for m in vol], dtype=int)
    n = te["nframes"][vi]
    if len(lab) != n:
        log(f"video {p.stem}: {len(lab)} labels for {n} frames, the shorter length is used")
    labels.append(lab[:n])

def frame_scores(features, sigma=3.0):
    per_video = []
    for vi in range(len(test_videos)):
        n = len(labels[vi]); total = np.zeros(n)
        for f in features:
            lo, hi = np.nanmin(scores_tr[f]), np.nanmax(scores_tr[f])
            z = (scores_te[f] - lo) / (hi - lo)
            m = (te["video"] == vi) & ~np.isnan(z) & (te["frame"] < n)
            best = np.full(n, -np.inf)
            np.maximum.at(best, te["frame"][m], z[m])
            best[np.isinf(best)] = 0.0  # a frame with no object of this kind adds nothing
            total += best
        per_video.append(gaussian_filter1d(total, sigma) if sigma else total)
    return per_video

def aucs(per_video):
    y = np.concatenate(labels); s = np.concatenate(per_video)
    macro = [roc_auc_score(l, v) for l, v in zip(labels, per_video) if 0 < l.sum() < len(l)]
    return {"micro": round(float(roc_auc_score(y, s)), 4), "macro": round(float(np.mean(macro)), 4), "macro_videos": len(macro)}

FEATS = ["velocity", "pose", "deep"]
result = {
    "benchmark": "CUHK Avenue, 21 test videos, frame level AUROC (micro over all frames, macro averaged per video)",
    "method": "attribute based VAD (Reiss and Hoshen, TMLR 2025), reimplemented from the paper",
    "components": {"objects": "torchvision maskrcnn_resnet50_fpn COCO_V1, confidence 0.8", "flow": "torchvision raft_large C_T_SKHT_V2",
                   "pose": "torchvision keypointrcnn_resnet50_fpn COCO_V1, matched to a person box at IoU 0.5", "deep": "openai/clip-vit-base-patch16 image features"},
    "paper": {"micro": 0.937, "macro": 0.963, "micro_with_raft": 0.857, "macro_with_raft": 0.897, "source": "arXiv 2212.00789 v2, Table 2 and the optical flow ablation"},
    "full": aucs(frame_scores(FEATS)),
    "single_feature": {f: aucs(frame_scores([f])) for f in FEATS},
    "without_smoothing": aucs(frame_scores(FEATS, sigma=0)),
    "frames": {"train": int(tr["nframes"].sum()), "test": int(te["nframes"].sum()), "anomalous_test": int(np.concatenate(labels).sum())},
    "objects": {"train": int(len(tr["video"])), "test": int(len(te["video"])), "train_with_pose": int((~np.isnan(tr["pose"]).any(1)).sum())},
    "minutes": round((time.time() - T0) / 60, 1),
}
Path("/kaggle/working/c7_avenue.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
'''


def notebook() -> dict:
    return {
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [{"cell_type": "code", "execution_count": None, "id": "c7-avenue", "metadata": {}, "outputs": [], "source": CELL}],
    }


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--avenue", default="tamkeensara/cuhk-avenue")
    ap.add_argument("--slug", default="tamkeensara/c7-avenue-attribute-vad")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)
    work = Path("runs/kaggle") / a.slug.split("/")[-1]
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / f"{a.slug.split('/')[-1]}.ipynb"
    nb_path.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    print(f"notebook {nb_path}")
    if a.no_wait:
        return 0
    rec = kr.run_notebook(nb_path, datasets=[a.avenue], gpu=True, internet=True, out=work, slug=a.slug,
                          file_pattern=r"\.json$|\.log$|\.npz$", on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
