# Parallax export cell for the Module 1 notebook parallax-v1.ipynb (VIGIL AI v3).
#
# Paste this as one new cell at the end of the notebook, after Part K, and run it in the same
# session (it reads the trained models from memory, so do not restart the kernel first). Attach
# the private dataset tamkeensara/parallax-code (Add Input) so the cell can install parallax.
#
# It writes two Parallax bundles into /kaggle/working and checks each one against the notebook:
#   bundle_anomaly_fall.zip        anomaly/fall: FALL_CLF_DEPLOY (Part C.1b) with its threshold,
#                                  persistence and the pose-window-v3 feature recipe.
#   bundle_anomaly_aggression.zip  anomaly/aggression: the SigLIP 2 image encoder and the
#                                  three-seed temporal head ensemble (UCF_ENS, Part B.4) as ONNX,
#                                  with AGGR_THR_UCF, smoothing and persistence.
# Download both zips from the Output tab and import them with: parallax bundle import <zip>
#
# Needs from earlier cells: enc, UCF_ENS, UCF_CLASSES, UCF_TEST, UCF_FEAT_DIR, load_feat,
# aggression_curve, persist_score, AGGR_THR_UCF, FALL_CLF_DEPLOY, FALL_THR_DEPLOY, CFG, RESULTS.
import glob
import json
import os
import subprocess
import sys
import warnings

try:
    import parallax  # noqa: F401
except ImportError:
    _wheels = sorted(glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))
    if not _wheels:
        raise RuntimeError("Parallax is not installed and no wheel was found. Attach the dataset tamkeensara/parallax-code.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"{_wheels[-1]}[train]"], check=True)

import cv2
import joblib
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import roc_auc_score
from transformers import AutoModel

from parallax.core.bundle import export_bundle
from parallax.modules.anomaly import recipes

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
TMP = OUT / "parallax_export_tmp"
TMP.mkdir(exist_ok=True)
NOTEBOOK = "parallax-v1"
TRAINING = {"notebook": NOTEBOOK, "author": "Module 1 owner", "platform": "kaggle"}

for name in ("enc", "UCF_ENS", "UCF_CLASSES", "AGGR_THR_UCF", "FALL_CLF_DEPLOY", "FALL_THR_DEPLOY"):
    if name not in globals():
        raise NameError(f"{name} is not defined; run Parts B and C of the notebook in this session first")


def _onnx_export(model, args, path, input_names, output_names, dynamic_axes):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(model, args, str(path), input_names=input_names, output_names=output_names,
                              dynamic_axes=dynamic_axes, opset_version=17, dynamo=False)
        except TypeError:
            torch.onnx.export(model, args, str(path), input_names=input_names, output_names=output_names,
                              dynamic_axes=dynamic_axes, opset_version=17)


# Fall: the deployment classifier and its video-level persistence rule.
fall_model = TMP / "model.joblib"
joblib.dump(FALL_CLF_DEPLOY, fall_model)
fall_recipe = Path(recipes.__file__).parent / recipes.RECIPES["pose-window-v3"]
fall_zip = export_bundle(
    out_dir=OUT / "bundle_anomaly_fall",
    module="anomaly",
    component="fall",
    name="fall-deploy-pose-window-v3",
    files={"model.joblib": fall_model, "features.py": fall_recipe},
    framework="sklearn",
    io={"features": "pose-window-v3", "window_seconds": float(CFG["fall_span_sec"])},
    metrics={"fall_deploy": RESULTS.get("fall_deploy", {}), "fall_v2": RESULTS.get("fall", {}),
             "protocol": {"pose_model": CFG.get("pose_model", "yolo11m-pose.pt"), "poses_per_second": 12.5}},
    calibration={"threshold": float(FALL_THR_DEPLOY), "persistence_windows": int(CFG["persist"])},
    training=TRAINING,
    licence={"data": "Le2i and UR Fall, research use only",
             "training_features": "keypoints from Ultralytics YOLO11-pose (AGPL-3.0); the bundle holds no YOLO weights"},
    limitations="Trained on YOLO11 keypoints at 12.5 poses per second; Parallax feeds RTMPose keypoints at the site sample rate.",
)
print("anomaly/fall:", fall_zip, f"(threshold {float(FALL_THR_DEPLOY):.4f}, persistence {int(CFG['persist'])})")


# Aggression, part 1: the SigLIP 2 image tower in float32, as the notebook's encoder computes it.
class SigLIPImage(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        f = self.model.get_image_features(pixel_values=pixel_values)
        f = f if torch.is_tensor(f) else f.pooler_output
        return F.normalize(f.float(), dim=-1)


siglip = AutoModel.from_pretrained(CFG["siglip_name"], torch_dtype=torch.float32, attn_implementation="eager").eval()
img_onnx = TMP / "image_encoder.onnx"
_onnx_export(SigLIPImage(siglip), (torch.randn(2, 3, enc.size, enc.size),), img_onnx, ["pixel_values"], ["embeddings"],
             {"pixel_values": {0: "batch"}, "embeddings": {0: "batch"}})

# The runtime must see frames the way training did: the frame copy stores 64x64 images, which the
# notebook resized to the encoder size with cubic interpolation.
input_res = 64 if globals().get("UCF_SOURCE") == "frames" else None
rng = np.random.default_rng(0)
probe = rng.integers(0, 255, (6, input_res or enc.size, input_res or enc.size, 3), dtype=np.uint8)
probe = np.stack([cv2.resize(p, (enc.size, enc.size), interpolation=cv2.INTER_CUBIC) for p in probe])
ref = enc.encode_images(torch.from_numpy(probe)).numpy()
mean = np.array(enc.proc.image_processor.image_mean, np.float32).reshape(1, 3, 1, 1)
std = np.array(enc.proc.image_processor.image_std, np.float32).reshape(1, 3, 1, 1)
px = (probe.transpose(0, 3, 1, 2).astype(np.float32) / 255.0 - mean) / std
got = ort.InferenceSession(str(img_onnx), providers=["CPUExecutionProvider"]).run(None, {"pixel_values": px})[0]
cos = float((ref * got).sum(1).min())
print(f"image encoder parity (ONNX float32 vs notebook float16): min cosine {cos:.4f}")
assert cos > 0.995, "the exported image encoder does not reproduce the notebook's embeddings"


# Aggression, part 2: the head ensemble, reduced to the per-snippet aggression score of B.4.
class AggressionScore(nn.Module):
    def __init__(self, ens, classes, aggr):
        super().__init__()
        self.ens = ens
        self.register_buffer("normal", torch.tensor([c == "Normal" for c in classes]))
        self.register_buffer("aggr", torch.tensor([float(c in aggr) for c in classes]))

    def forward(self, features):
        valid = torch.ones(features.shape[0], features.shape[1], dtype=torch.bool, device=features.device)
        logit, cls_logits, _ = self.ens(features, valid)
        p = torch.softmax(cls_logits.masked_fill(self.normal, -1e9), dim=-1)
        return torch.sigmoid(logit) * (p * self.aggr).sum(-1)


scorer = AggressionScore(UCF_ENS.cpu().float().eval(), UCF_CLASSES, CFG["aggr_classes"]).eval()
head_onnx = TMP / "aggression_head.onnx"
if hasattr(torch.backends, "mha"):
    torch.backends.mha.set_fastpath_enabled(False)
with torch.no_grad():
    _onnx_export(scorer, (torch.randn(1, 48, enc.dim),), head_onnx, ["features"], ["scores"],
                 {"features": {0: "batch", 1: "snippets"}, "scores": {0: "batch", 1: "snippets"}})
head_sess = ort.InferenceSession(str(head_onnx), providers=["CPUExecutionProvider"])

worst = 0.0
for L in (16, 64, 300):
    x = torch.from_numpy(rng.standard_normal((1, L, enc.dim)).astype(np.float32))
    x = F.normalize(x, dim=-1)
    with torch.no_grad():
        want = scorer(x).numpy()
    worst = max(worst, float(np.abs(head_sess.run(None, {"features": x.numpy()})[0] - want).max()))
print(f"aggression head parity at 16, 64 and 300 snippets: max abs difference {worst:.2e}")
assert worst < 1e-3, "the exported head does not match the notebook's ensemble at every length"
UCF_ENS.to(device)

# End to end on the official test videos: the ONNX head on cached features, smoothed and with the
# persistence rule exactly as Part B.4, must reproduce the notebook's test AUC.
smooth = 3
ys, onnx_scores, nb_scores = [], [], []
for it in UCF_TEST:
    f = load_feat(it["name"], UCF_FEAT_DIR)
    if f is None:
        continue
    s = head_sess.run(None, {"features": f[None].astype(np.float32)})[0][0]
    if len(s) >= smooth:
        s = np.convolve(s, np.ones(smooth) / smooth, mode="same")
    onnx_scores.append(persist_score(s, CFG["persist"]))
    nb_scores.append(persist_score(aggression_curve(UCF_ENS, f, UCF_CLASSES), CFG["persist"]))
    ys.append(int(it["cls"] in CFG["aggr_classes"]))
auc_onnx, auc_nb = roc_auc_score(ys, onnx_scores), roc_auc_score(ys, nb_scores)
print(f"aggression test video AUC: ONNX {auc_onnx:.4f}, notebook {auc_nb:.4f} ({sum(ys)} aggression of {len(ys)} videos)")
assert abs(auc_onnx - auc_nb) < 0.005, "ONNX scoring differs from the notebook on the test videos"

snippet_frames = int(CFG["snippet"])
agg_zip = export_bundle(
    out_dir=OUT / "bundle_anomaly_aggression",
    module="anomaly",
    component="aggression",
    name="siglip2-ucf-temporal-head",
    files={"image_encoder.onnx": img_onnx, "head.onnx": head_onnx},
    framework="onnx",
    io={
        "features": "siglip2-snippet-sequence",
        "image_encoder": "image_encoder.onnx",
        "image_input": "pixel_values",
        "image_output": "embeddings",
        "head": "head.onnx",
        "head_input": "features",
        "head_output": "scores",
        "embedding_dim": int(enc.dim),
        "snippet_seconds": snippet_frames / 30.0,
        "context_snippets": 64,
        "lookahead_snippets": 0 if CFG["causal"] else int(CFG["ucf_window"]) // 2,
        "smooth_snippets": smooth,
        "classes": list(UCF_CLASSES),
        "aggression_classes": list(CFG["aggr_classes"]),
    },
    preprocess={
        "color": "RGB",
        "train_resolution": input_res,
        "resize": "area to train_resolution, then cubic to input_size" if input_res else "area or linear to input_size",
        "input_size": [int(enc.size), int(enc.size)],
        "mean": [float(v) for v in mean.ravel()],
        "std": [float(v) for v in std.ravel()],
    },
    metrics={"aggression_ucf": RESULTS.get("aggression_ucf", {}), "ucf": {k: v for k, v in RESULTS.get("ucf", {}).items() if k != "runs"},
             "export_check": {"test_video_auc_onnx": round(auc_onnx, 4), "test_video_auc_notebook": round(auc_nb, 4),
                              "image_encoder_min_cosine": round(cos, 4), "head_max_abs_diff": worst}},
    calibration={"threshold": float(AGGR_THR_UCF), "persistence_windows": int(CFG["persist"])},
    training=TRAINING,
    licence={"model": "SigLIP 2 weights Apache-2.0", "data": "UCF-Crime, research use only"},
    intended_use="Tier 2 second look on camera segments that Tier 1 flagged; scores physical aggression (Fighting, Assault, Abuse).",
    limitations=(
        "Trained on 64x64 UCF-Crime frames, so it sees little detail; few test positives (about ten videos). "
        "Not causal: a snippet is final only after lookahead_snippets more snippets."
    ),
)
print("anomaly/aggression:", agg_zip, f"(threshold {float(AGGR_THR_UCF):.4f}, persistence {int(CFG['persist'])})")
print(json.dumps({"fall": str(fall_zip), "aggression": str(agg_zip)}, indent=2))
