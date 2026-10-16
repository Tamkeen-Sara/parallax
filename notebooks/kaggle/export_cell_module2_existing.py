# Parallax export cell for Module 2 (appearance Re-ID).
#
# Paste this as the last cell of an existing notebook, for example nazar-module2.ipynb, and run
# it after training. It writes /kaggle/working/bundle_reid_appearance.zip, which the platform
# imports with: parallax bundle import bundle_reid_appearance.zip
#
# It reads objects your notebook already has. Each _pick(...) line below tries the listed
# variable names in order; if your notebook uses a different name, put it first in the list,
# or replace the call with the variable itself.
#
#   ENCODER      torch.nn.Module mapping normalised images float32 [N, 3, H, W] to embeddings
#                [N, D]. For nazar-module2, this is the fine-tuned CLIP image tower (the
#                encoder the notebook evaluates, not the frozen "pretrained" baseline row).
#                If your encoder is a function rather than a module, wrap it in a small
#                torch.nn.Module whose forward calls it.
#   INPUT_SIZE   [H, W] the encoder expects. CLIP's own preprocessing is [224, 224]; Re-ID
#                fine-tuning usually uses [256, 128].
#   MEAN, STD    the normalisation used in training. Defaults are CLIP's values.
#   VAL_FEATS, VAL_PIDS, VAL_CAMS
#                embeddings, person ids and camera ids of held-out identities that were not
#                trained on. They are used to fit tau_accept, tau_reject and margin_ambiguous.
#                If the notebook already chose thresholds, set CALIBRATION instead and these
#                can be absent.
#   METRICS      retrieval numbers the notebook printed, keyed by dataset, for example
#                {"market1501": {"rank1": 0.91, "mAP": 0.80}}.
import json
import os
import subprocess
import sys

try:
    import parallax  # noqa: F401
except ImportError:
    # The GitHub repository is private, so Parallax is installed from a wheel. On Kaggle, attach the
    # private dataset tamkeensara/parallax-code (Add Input). On Colab, mount Google Drive and put
    # the wheel in MyDrive/parallax/, or set PARALLAX_WHEEL to its path before running this cell.
    import glob

    _wheels = sorted(glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))
    _wheels += sorted(glob.glob("/content/drive/MyDrive/parallax/parallax-*.whl"))
    if globals().get("PARALLAX_WHEEL"):
        _wheels.append(globals()["PARALLAX_WHEEL"])
    if not _wheels:
        raise RuntimeError(
            "Parallax is not installed and no wheel was found. On Kaggle, attach the dataset tamkeensara/parallax-code; "
            "on Colab, mount Google Drive and copy parallax-0.1.0-py3-none-any.whl into MyDrive/parallax/."
        )
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"{_wheels[-1]}[train]"], check=True)

from parallax.core.bundle import config_hash, export_bundle


def _pick(*names, default=None, required=True):
    for n in names:
        if n in globals():
            return globals()[n]
    if not required:
        return default
    raise NameError(f"none of {names} is defined in this notebook; edit the export cell to point at your variable")


ENCODER = _pick("ENCODER", "encoder", "reid_encoder", "model")
INPUT_SIZE = list(_pick("INPUT_SIZE", "input_size", default=[256, 128], required=False))
MEAN = list(_pick("MEAN", default=[0.48145466, 0.4578275, 0.40821073], required=False))
STD = list(_pick("STD", default=[0.26862954, 0.26130258, 0.27577711], required=False))
CALIBRATION = _pick("CALIBRATION", default=None, required=False)
METRICS = _pick("METRICS", "metrics", default={}, required=False)
NAME = _pick("BUNDLE_NAME", default="clip-reid-vitb16-nazar", required=False)
NOTEBOOK_CONFIG = _pick("CFG", "CONFIG", "config", default={}, required=False)
DATASETS = _pick("DATASETS_USED", default=[{"name": "market1501"}], required=False)
OUT_DIR = _pick("EXPORT_DIR", default=next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), "."), required=False)

from parallax.pipelines.training.reid.calibrate import calibrate
from parallax.pipelines.training.reid.export import export_onnx, onnx_parity

if CALIBRATION is None:
    CALIBRATION = calibrate(_pick("VAL_FEATS", "val_feats"), _pick("VAL_PIDS", "val_pids"), _pick("VAL_CAMS", "val_cams"))
missing = [k for k in ("tau_accept", "tau_reject", "margin_ambiguous") if k not in CALIBRATION]
if missing:
    raise ValueError(f"CALIBRATION is missing {missing}")

onnx_path = export_onnx(ENCODER, os.path.join(OUT_DIR, "reid_appearance.onnx"), INPUT_SIZE)
parity = onnx_parity(ENCODER, onnx_path, INPUT_SIZE)
print("ONNX parity, max abs diff:", parity["max_abs_diff"])
if parity["max_abs_diff"] > 1e-3:
    raise RuntimeError("the ONNX model does not match torch; check for layers that behave differently in eval mode")

embedding_dim = parity["checked_shapes"][0][1]
try:
    cfg_hash = config_hash(dict(NOTEBOOK_CONFIG)) if NOTEBOOK_CONFIG else None
except Exception:
    cfg_hash = None

zip_path = export_bundle(
    out_dir=os.path.join(OUT_DIR, "bundle_reid_appearance"),
    module="reid",
    component="appearance",
    name=NAME,
    files={"model.onnx": onnx_path},
    framework="onnx",
    io={"input": "images", "output": "embeddings", "embedding_dim": int(embedding_dim)},
    preprocess={"input_size": INPUT_SIZE, "mean": MEAN, "std": STD, "color": "RGB"},
    metrics=METRICS,
    calibration=dict(CALIBRATION),
    training={
        "datasets": DATASETS,
        "config_hash": cfg_hash,
        "notebook": "nazar-module2",
        "platform": "kaggle" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "local",
        "onnx_parity": parity,
    },
    licence={"weights": "Fine-tuned from OpenAI CLIP ViT-B/16 (MIT licence)", "data": "Research datasets, research use only"},
)
print("bundle written:", zip_path)
print(json.dumps({k: CALIBRATION[k] for k in ("tau_accept", "tau_reject", "margin_ambiguous")}, indent=2))

# Optional: publish next to the notebook's existing Hugging Face output (tamkeenSara/nazar-memory,
# path module2). Runs only when the notebook already holds a token in HF_TOKEN.
HF_TOKEN_VALUE = _pick("HF_TOKEN", default=None, required=False)
if HF_TOKEN_VALUE:
    from huggingface_hub import HfApi

    HfApi(token=HF_TOKEN_VALUE).upload_file(
        path_or_fileobj=str(zip_path),
        path_in_repo=f"module2/bundles/{os.path.basename(str(zip_path))}",
        repo_id=_pick("HF_REPO_ID", default="tamkeenSara/nazar-memory", required=False),
        repo_type=_pick("HF_REPO_TYPE", default="dataset", required=False),
    )
    print("uploaded the bundle to Hugging Face")
