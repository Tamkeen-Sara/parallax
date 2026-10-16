# Parallax export cell for Module 3 (natural-language person search, search/text_image).
#
# Paste this as the last cell of the Module 3 notebook (Kaggle or Colab) and run it. It writes
# bundle_search_text_image.zip with two ONNX towers and the tokenizer file, which the platform
# imports with: parallax bundle import bundle_search_text_image.zip
#
# Each _pick(...) line tries the listed variable names in order. If your notebook uses another
# name, put it first in the list, or replace the call with the variable itself.
#
#   HF_CLIP_MODEL   a Hugging Face transformers CLIPModel. When it is defined, both towers are built
#                   from its get_image_features and get_text_features, and HF_TOKENIZER (for example
#                   processor.tokenizer) is saved as tokenizer.json and checked against the model.
#   CLIP_MODEL      an open_clip model (has encode_image and encode_text). When it is defined,
#                   both towers are built from it automatically.
#   IMAGE_ENCODER   otherwise: torch.nn.Module mapping normalised images [N, 3, H, W] to [N, D].
#   TEXT_ENCODER    otherwise: torch.nn.Module mapping token ids int64 [N, CONTEXT_LENGTH] to [N, D].
#   TOKENIZER_FILE  a tokenizer.json (Hugging Face tokenizers format), which the runtime loads. For an
#                   open_clip CLIP model it is fetched and checked automatically; for a Hugging Face
#                   model, give HF_TOKENIZER instead, or call tokenizer.save_pretrained(dir) and point
#                   at dir/tokenizer.json.
#   INPUT_SIZE, MEAN, STD   image preprocessing (CLIP defaults: 224x224 and CLIP statistics).
#   RESIZE_MODE     how a person crop reaches INPUT_SIZE: "stretch" (the whole crop is resized and
#                   its aspect ratio ignored) or "center_crop" (CLIPProcessor's default, which cuts
#                   off the head and feet of a tall crop). It must match what the model was trained
#                   with; see preprocess_crops in parallax/modules/search/module.py.
#   MIN_SCORE       the lowest text-to-image cosine similarity the search will return.
#   METRICS         numbers the notebook printed, for example {"market1501_text": {"rank1": 0.4}}.
#   BUNDLE_NAME, NOTEBOOK_NAME, LICENCE   names recorded in the manifest.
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


def _as_embedding(output):
    # Depending on the transformers version, get_*_features returns a tensor or an output object.
    if torch.is_tensor(output):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(output, attr, None)
        if val is not None:
            return val
    raise TypeError(f"unexpected output type from get_*_features: {type(output)}")


class _HFImageTower(torch.nn.Module):
    def __init__(self, hf_model):
        super().__init__()
        self.m = hf_model

    def forward(self, images):
        return _as_embedding(self.m.get_image_features(pixel_values=images))


class _HFTextTower(torch.nn.Module):
    def __init__(self, hf_model):
        super().__init__()
        self.m = hf_model

    def forward(self, input_ids):
        return _as_embedding(self.m.get_text_features(input_ids=input_ids))


OUT_DIR = _pick("EXPORT_DIR", default=next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), "."), required=False)
INPUT_SIZE = list(_pick("INPUT_SIZE", default=[224, 224], required=False))
MEAN = list(_pick("MEAN", default=[0.48145466, 0.4578275, 0.40821073], required=False))
STD = list(_pick("STD", default=[0.26862954, 0.26130258, 0.27577711], required=False))
CONTEXT_LENGTH = int(_pick("CONTEXT_LENGTH", default=77, required=False))
MIN_SCORE = float(_pick("MIN_SCORE", "min_score", default=0.2, required=False))
METRICS = _pick("METRICS", "metrics", default={}, required=False)
NAME = _pick("BUNDLE_NAME", default="clip-vitb16-text-image", required=False)
RESIZE_MODE = str(_pick("RESIZE_MODE", default="stretch", required=False))
if RESIZE_MODE not in ("stretch", "center_crop"):
    raise ValueError(f"RESIZE_MODE must be 'stretch' or 'center_crop', not {RESIZE_MODE!r}")
QUERY_CHECKS = ("a man in a red shirt with dark trousers", "woman in a white shalwar kameez with a black backpack", "blue dupatta and an abaya")

HF_CLIP_MODEL = _pick("HF_CLIP_MODEL", default=None, required=False)
CLIP_MODEL = _pick("CLIP_MODEL", "clip_model", default=None, required=False)
TOKENIZER_FILE = _pick("TOKENIZER_FILE", default=None, required=False)
if HF_CLIP_MODEL is not None:
    HF_CLIP_MODEL = HF_CLIP_MODEL.cpu().float().eval()
    IMAGE_ENCODER, TEXT_ENCODER = _HFImageTower(HF_CLIP_MODEL), _HFTextTower(HF_CLIP_MODEL)
    HF_TOKENIZER = _pick("HF_TOKENIZER", "tokenizer", default=None, required=TOKENIZER_FILE is None)
    if TOKENIZER_FILE is None:
        _tok_dir = os.path.join(OUT_DIR, "hf_tokenizer")
        HF_TOKENIZER.save_pretrained(_tok_dir)
        TOKENIZER_FILE = os.path.join(_tok_dir, "tokenizer.json")
        if not os.path.exists(TOKENIZER_FILE):
            raise RuntimeError("HF_TOKENIZER did not write tokenizer.json; load the fast tokenizer (use_fast=True)")
    if HF_TOKENIZER is not None:
        # The runtime tokenizes with tokenizer.json, pads with 0 and sends no attention mask. Check that
        # this gives the same text embeddings as the Hugging Face tokenizer with its attention mask.
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(TOKENIZER_FILE)
        _tok.no_padding()
        _tok.enable_truncation(max_length=CONTEXT_LENGTH)
        _queries = list(QUERY_CHECKS) + list(_pick("CHECK_CAPTIONS", default=[], required=False))[:8]
        with torch.no_grad():
            for _q in _queries:
                _ids = _tok.encode(_q).ids
                _padded = torch.zeros(1, CONTEXT_LENGTH, dtype=torch.long)
                _padded[0, : len(_ids)] = torch.tensor(_ids)
                _enc = HF_TOKENIZER([_q], return_tensors="pt", truncation=True, max_length=CONTEXT_LENGTH)
                if _enc["input_ids"][0].tolist() != _ids:
                    raise RuntimeError(f"tokenizer.json and HF_TOKENIZER give different token ids for {_q!r}")
                _ref = torch.nn.functional.normalize(_as_embedding(HF_CLIP_MODEL.get_text_features(**_enc)), dim=-1)
                _got = torch.nn.functional.normalize(TEXT_ENCODER(_padded), dim=-1)
                _cos = float((_ref * _got).sum())
                if _cos < 0.9999:
                    raise RuntimeError(f"zero padding changes the text embedding of {_q!r} (cosine {_cos:.5f}); the runtime would not match training")
        print(f"tokenizer.json with zero padding reproduces the model's text embeddings on {len(_queries)} queries")
elif CLIP_MODEL is not None:
    IMAGE_ENCODER, TEXT_ENCODER = _ImageTower(CLIP_MODEL), _TextTower(CLIP_MODEL)
else:
    IMAGE_ENCODER = _pick("IMAGE_ENCODER", "image_encoder")
    TEXT_ENCODER = _pick("TEXT_ENCODER", "text_encoder")

TOKENIZER_TYPE = "hf_tokenizers"  # the runtime loads tokenizer.json with the Hugging Face tokenizers library
if TOKENIZER_FILE is None:
    # open_clip's CLIP models use OpenAI's BPE vocabulary. The runtime needs it as tokenizer.json, which
    # OpenAI's CLIP repository on Hugging Face provides; the ids are checked against open_clip below.
    from huggingface_hub import hf_hub_download

    TOKENIZER_FILE = hf_hub_download("openai/clip-vit-base-patch16", "tokenizer.json")
    try:
        import open_clip
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(TOKENIZER_FILE)
        for _q in ("a man in a red shirt with dark trousers", "woman in a white shalwar kameez with a black backpack", "blue dupatta and an abaya"):
            _ref = open_clip.tokenize([_q], context_length=CONTEXT_LENGTH)[0].numpy()
            _ids = _tok.encode(_q).ids[:CONTEXT_LENGTH]
            _got = np.zeros(CONTEXT_LENGTH, np.int64)
            _got[: len(_ids)] = _ids
            if not np.array_equal(_ref, _got):
                raise RuntimeError(f"tokenizer.json does not reproduce open_clip's token ids for {_q!r}; set TOKENIZER_FILE to your model's tokenizer.json")
        print("tokenizer.json reproduces open_clip's token ids")
    except ImportError:
        print("open_clip or tokenizers is not installed, so the tokenizer was not cross-checked")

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
    preprocess={"input_size": INPUT_SIZE, "mean": MEAN, "std": STD, "color": "RGB", "resize_mode": RESIZE_MODE},
    metrics=METRICS,
    calibration={"min_score": MIN_SCORE},
    training={
        "notebook": _pick("NOTEBOOK_NAME", default="nazar-module-3-poc", required=False),
        "onnx_parity": {"image_max_abs_diff": img_parity["max_abs_diff"], "text_max_abs_diff": text_diff},
        **dict(_pick("TRAINING_INFO", default={}, required=False)),
    },
    licence={"weights": str(_pick("LICENCE", default="OpenAI CLIP ViT-B/16 (MIT licence)", required=False))},
)
print("bundle written:", zip_path)
