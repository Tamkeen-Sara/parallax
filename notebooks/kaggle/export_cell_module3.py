# Parallax export cell for Module 3 (natural-language person search, search/text_image).
#
# Paste this as the last cell of the Module 3 notebook (Kaggle or Colab) and run it. It writes
# bundle_search_text_image.zip with two ONNX towers and the tokenizer file, which the platform
# imports with: parallax bundle import bundle_search_text_image.zip
#
# Each _pick(...) line tries the listed variable names in order. If your notebook uses another
# name, put it first in the list, or replace the call with the variable itself.
#
#   CLIP_MODEL      an open_clip model (has encode_image and encode_text). When it is defined,
#                   both towers are built from it automatically.
#   IMAGE_ENCODER   otherwise: torch.nn.Module mapping normalised images [N, 3, H, W] to [N, D].
#   TEXT_ENCODER    otherwise: torch.nn.Module mapping token ids int64 [N, CONTEXT_LENGTH] to [N, D].
#   TOKENIZER_FILE  the file the runtime tokenizer loads. For open_clip this is the BPE vocabulary
#                   (found automatically); for a Hugging Face tokenizer, call
#                   tokenizer.save_pretrained(dir) and point at dir/tokenizer.json.
#   INPUT_SIZE, MEAN, STD   image preprocessing (CLIP defaults: 224x224 and CLIP statistics).
#   MIN_SCORE       the lowest text-to-image cosine similarity the search will return.
#   METRICS         numbers the notebook printed, for example {"market1501_text": {"rank1": 0.4}}.
import os
import subprocess
import sys

try:
    import parallax  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/Tamkeen-Sara/parallax"], check=True)

import numpy as np
import torch

from parallax.core.bundle import export_bundle
from parallax.pipelines.training.reid.export import export_onnx, onnx_parity


def _pick(*names, default=None, required=True):
    for n in names:
        if n in globals() and globals()[n] is not None:
            return globals()[n]
    if not required:
        return default
    raise NameError(f"none of {names} is defined in this notebook; edit the export cell to point at your variable")


class _ImageTower(torch.nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.m = clip_model

    def forward(self, images):
        return self.m.encode_image(images)


class _TextTower(torch.nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.m = clip_model

    def forward(self, input_ids):
        return self.m.encode_text(input_ids)


OUT_DIR = _pick("EXPORT_DIR", default=next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), "."), required=False)
INPUT_SIZE = list(_pick("INPUT_SIZE", default=[224, 224], required=False))
MEAN = list(_pick("MEAN", default=[0.48145466, 0.4578275, 0.40821073], required=False))
STD = list(_pick("STD", default=[0.26862954, 0.26130258, 0.27577711], required=False))
CONTEXT_LENGTH = int(_pick("CONTEXT_LENGTH", default=77, required=False))
MIN_SCORE = float(_pick("MIN_SCORE", "min_score", default=0.2, required=False))
METRICS = _pick("METRICS", "metrics", default={}, required=False)
NAME = _pick("BUNDLE_NAME", default="clip-vitb16-text-image", required=False)

CLIP_MODEL = _pick("CLIP_MODEL", "clip_model", default=None, required=False)
if CLIP_MODEL is not None:
    IMAGE_ENCODER, TEXT_ENCODER = _ImageTower(CLIP_MODEL), _TextTower(CLIP_MODEL)
else:
    IMAGE_ENCODER = _pick("IMAGE_ENCODER", "image_encoder")
    TEXT_ENCODER = _pick("TEXT_ENCODER", "text_encoder")

TOKENIZER_FILE = _pick("TOKENIZER_FILE", default=None, required=False)
TOKENIZER_TYPE = _pick("TOKENIZER_TYPE", default="open_clip_bpe", required=False)
if TOKENIZER_FILE is None:
    try:
        from open_clip.tokenizer import default_bpe

        TOKENIZER_FILE = default_bpe()
    except Exception as e:
        raise NameError("set TOKENIZER_FILE to the tokenizer file the runtime should load") from e

# Image tower: the shared exporter checks it against torch with onnxruntime.
image_onnx = export_onnx(IMAGE_ENCODER, os.path.join(OUT_DIR, "search_image.onnx"), INPUT_SIZE, input_name="images", output_name="embeddings")
img_parity = onnx_parity(IMAGE_ENCODER, image_onnx, INPUT_SIZE)
embedding_dim = img_parity["checked_shapes"][0][1]

# Text tower: exported with a dynamic batch axis and checked on random token ids.
import warnings

import onnxruntime as ort

text_onnx = os.path.join(OUT_DIR, "search_text.onnx")
TEXT_ENCODER = TEXT_ENCODER.cpu().float().eval()
ids = torch.randint(1, 400, (2, CONTEXT_LENGTH), dtype=torch.long)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    kwargs = dict(input_names=["input_ids"], output_names=["embeddings"], dynamic_axes={"input_ids": {0: "batch"}, "embeddings": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(TEXT_ENCODER, ids, text_onnx, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(TEXT_ENCODER, ids, text_onnx, **kwargs)
check_ids = torch.randint(1, 400, (3, CONTEXT_LENGTH), dtype=torch.long)
with torch.no_grad():
    ref = TEXT_ENCODER(check_ids).numpy()
got = ort.InferenceSession(text_onnx, providers=["CPUExecutionProvider"]).run(None, {"input_ids": check_ids.numpy()})[0]
text_diff = float(np.abs(got - ref).max())
print("ONNX parity, image tower:", img_parity["max_abs_diff"], "text tower:", text_diff)
if max(img_parity["max_abs_diff"], text_diff) > 1e-3:
    raise RuntimeError("an ONNX tower does not match torch; check the export")
if got.shape[1] != embedding_dim:
    raise RuntimeError(f"image embeddings have {embedding_dim} dimensions but text embeddings have {got.shape[1]}")

tok_name = os.path.basename(str(TOKENIZER_FILE))
zip_path = export_bundle(
    out_dir=os.path.join(OUT_DIR, "bundle_search_text_image"),
    module="search",
    component="text_image",
    name=NAME,
    files={"image.onnx": image_onnx, "text.onnx": text_onnx, tok_name: TOKENIZER_FILE},
    framework="onnx",
    io={
        "image_model": "image.onnx",
        "text_model": "text.onnx",
        "tokenizer": tok_name,
        "tokenizer_type": TOKENIZER_TYPE,
        "context_length": CONTEXT_LENGTH,
        "image_input": "images",
        "text_input": "input_ids",
        "output": "embeddings",
        "embedding_dim": int(embedding_dim),
    },
    preprocess={"input_size": INPUT_SIZE, "mean": MEAN, "std": STD, "color": "RGB"},
    metrics=METRICS,
    calibration={"min_score": MIN_SCORE},
    training={
        "notebook": _pick("NOTEBOOK_NAME", default="nazar-module-3-poc", required=False),
        "onnx_parity": {"image_max_abs_diff": img_parity["max_abs_diff"], "text_max_abs_diff": text_diff},
    },
    licence={"weights": "OpenAI CLIP ViT-B/16 (MIT licence)"},
)
print("bundle written:", zip_path)
