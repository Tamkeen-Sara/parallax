"""Build notebooks/kaggle/parallax_m3_search.ipynb, the reproducible Module 3 training notebook.

The notebook keeps Furqan's recipe from fyp_module_3.ipynb (Hugging Face CLIP ViT-B/32, symmetric
contrastive loss, AdamW at learning rate 1e-6, batch 64, 10 epochs, all 37,010 training pairs,
his two recall functions and the zero-shot baseline) and changes three things:

* Images are preprocessed by ``preprocess_crops``, copied here from
  ``parallax/modules/search/module.py``, in ``stretch`` mode, so training sees exactly the pixels
  the live search will give the model. ``CLIPProcessor`` would centre-crop a tall person crop and
  cut off the head and the feet.
* The best epoch is chosen on the validation split and only its weights (a state dict) are saved.
* The notebook ends with ``notebooks/kaggle/export_cell_module3.py``, which writes the
  ``search/text_image`` bundle.

Run ``python scripts/module3/build_notebook.py`` after changing this file, the runtime's
``preprocess_crops`` or the export cell; ``tests/test_module3.py`` fails while the notebook is stale.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "notebooks" / "kaggle" / "parallax_m3_search.ipynb"
NOTEBOOK_V2 = REPO / "notebooks" / "kaggle" / "parallax_m3_search_v2.ipynb"
EXPORT_CELL = REPO / "notebooks" / "kaggle" / "export_cell_module3.py"


def _preprocess_source() -> str:
    from parallax.modules.search import module

    return f"RESIZE_MODES = {module.RESIZE_MODES!r}\n\n\n" + inspect.getsource(module.preprocess_crops)


INTRO = """# Parallax Module 3: text-to-person search on RSTPReid

This notebook trains the model behind Module 3's natural-language person search and packages it
as a `search/text_image` bundle that the Parallax platform loads without any code change.

**Recipe (from Furqan's proof of concept, `fyp_module_3.ipynb`).** The Hugging Face checkpoint
`openai/clip-vit-base-patch32` is fully fine-tuned on RSTPReid (20,505 images of 4,101 people,
two captions per image) with the symmetric contrastive loss: in a batch of N image and caption
pairs, the N by N similarity matrix is pushed up on the diagonal and down elsewhere, in both
directions. AdamW, learning rate 1e-6, weight decay 0.01, batch 64, 10 epochs, all 37,010
training pairs. Evaluation uses his two recall functions on the test split: the exact image must
be retrieved, or any image of the right person counts.

**What changed for the platform.**

1. *Preprocessing.* `CLIPProcessor` resizes the shorter side to 224 and cuts a 224 by 224 square
   from the centre. A person crop is about three times taller than wide, so that square keeps only
   the torso and loses the head and the feet, which captions often describe. The live search
   resizes the whole crop to 224 by 224 instead (`stretch`). Training here uses the same function
   as the runtime, so the model learns from the same pixels it will see on campus footage.
2. *Checkpoints.* After each epoch the model is scored on the validation split, and only the
   weights of the best epoch are kept (a state dict, without optimiser state).
3. *Export.* The last cell writes `bundle_search_text_image.zip` with ONNX image and text towers,
   the tokenizer and the metrics, ready for `parallax bundle import`.

The attribute re-ranking, FAISS index and report generation parts of the proof of concept are not
part of the bundle and are left out here."""

INSTALL = """import glob
import json
import subprocess
import sys

# transformers, torch, OpenCV and pandas are preinstalled on Kaggle. gdown is only needed when the
# RSTPReid dataset is not attached and has to be downloaded from Google Drive.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=False)

# Parallax (for the export cell at the end) is installed now, before OpenCV and torch are imported,
# from the private dataset tamkeensara/parallax-code. BUILD.json says which commit the wheel is.
wheels = sorted(glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))
if wheels:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"{wheels[-1]}[train]"], check=True)
    for build in glob.glob("/kaggle/input/**/BUILD.json", recursive=True):
        print(json.load(open(build)))
else:
    print("no Parallax wheel attached; the export cell will look for one again")"""

CONFIG = """import glob
import json
import os
import random
import time
import zipfile

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
MODEL_NAME = "openai/clip-vit-base-patch32"
MAX_TRAIN_SAMPLES = 37010
BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-6
WEIGHT_DECAY = 0.01
SEED = 0
# The runtime feeds the image tower a 224 by 224 input made by stretching the whole person crop.
INPUT_SIZE = [224, 224]
RESIZE_MODE = "stretch"
# Training stops early if the next epoch would end after this many hours, so a slow GPU cannot run
# past Kaggle's session limit. The number of epochs actually run is recorded in the bundle.
TIME_BUDGET_HOURS = 2.5
NUM_WORKERS = min(4, os.cpu_count() or 1)
BEST_PATH = os.path.join(WORK_DIR, "m3_clip_rstpreid_best_state_dict.pt")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
print("torch", torch.__version__, "transformers", transformers.__version__, "opencv", cv2.__version__)"""

DATA_MD = """## Data

The notebook looks for RSTPReid among the attached Kaggle datasets first (the mirror
`hoanggvo/rstpreid` has the original layout: `data_captions.json` and `imgs/`). If it is not
attached, it downloads the original zip from Google Drive with `gdown`, as the proof of concept
did. Each image has two captions, so the table has one row per image and caption pair."""

DATA = """GDRIVE_FILE_ID = "1HTeDZUVrZr6nL56ZlkYBNqjSWh3IGV2X"


def find_captions(root):
    hits = glob.glob(os.path.join(root, "**", "data_captions.json"), recursive=True)
    return hits[0] if hits else None


captions_path = find_captions("/kaggle/input") if os.path.isdir("/kaggle/input") else None
if captions_path is None:
    import gdown

    os.makedirs("/tmp/rstpreid", exist_ok=True)
    zip_path = "/tmp/rstpreid/RSTPReid.zip"
    gdown.download(id=GDRIVE_FILE_ID, output=zip_path, quiet=False)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall("/tmp/rstpreid")
    captions_path = find_captions("/tmp/rstpreid")
assert captions_path, "data_captions.json not found; attach hoanggvo/rstpreid or check the download"
DATA_DIR = os.path.dirname(captions_path)
print("DATA_DIR =", DATA_DIR)

with open(captions_path, "r") as f:
    raw = json.load(f)
rows = []
for entry in raw:
    img_path = os.path.join(DATA_DIR, "imgs", entry["img_path"])
    for caption in entry["captions"]:
        rows.append({"image_path": img_path, "caption": caption, "person_id": entry["id"], "split": entry["split"]})
df = pd.DataFrame(rows)
print("pairs:", df.shape[0])
print(df.groupby("split").size())
train_df = df[df["split"] == "train"]
if MAX_TRAIN_SAMPLES:
    train_df = train_df.sample(min(MAX_TRAIN_SAMPLES, len(train_df)), random_state=0)
val_df = df[df["split"] == "val"]
test_df = df[df["split"] == "test"]"""

PRE_MD = """## Preprocessing shared with the runtime

`preprocess_crops` below is copied from `parallax/modules/search/module.py`; a test in the
Parallax repository checks that both copies give identical pixels. It reads OpenCV's BGR images,
resizes them to `INPUT_SIZE` in `RESIZE_MODE`, converts to RGB and normalises with CLIP's mean
and standard deviation. Only the tokenizer is taken from `CLIPProcessor`; its image transform is
used once, for reference, to show what the centre crop costs the zero-shot model."""

DATASETS = """processor = CLIPProcessor.from_pretrained(MODEL_NAME)
tokenizer = processor.tokenizer
MEAN = [float(v) for v in processor.image_processor.image_mean]
STD = [float(v) for v in processor.image_processor.image_std]
CONTEXT_LENGTH = 77


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img


class PersonTextDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = preprocess_crops([load_image(row["image_path"])], INPUT_SIZE, MEAN, STD, RESIZE_MODE)[0]
        return torch.from_numpy(x), row["caption"], int(row["person_id"])


class ImageDataset(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return torch.from_numpy(preprocess_crops([load_image(self.paths[idx])], INPUT_SIZE, MEAN, STD, RESIZE_MODE)[0])


class Collate:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        images, captions, pids = zip(*batch)
        enc = self.tokenizer(list(captions), return_tensors="pt", padding=True, truncation=True, max_length=CONTEXT_LENGTH)
        return {
            "pixel_values": torch.stack(images),
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "person_ids": torch.tensor(pids),
        }"""

EMBED = """def _as_embedding(output):
    \"\"\"Normalise across transformers versions: some return a tensor, others an output object.\"\"\"
    if torch.is_tensor(output):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(output, attr, None)
        if val is not None:
            return val
    raise TypeError(f"Unexpected output type from get_*_features: {type(output)}")


@torch.no_grad()
def embed_images(model, image_paths, batch_size=64):
    model.eval()
    loader = DataLoader(ImageDataset(image_paths), batch_size=batch_size, num_workers=NUM_WORKERS)
    embeds = []
    for x in loader:
        feats = _as_embedding(model.get_image_features(pixel_values=x.to(DEVICE)))
        embeds.append(F.normalize(feats, dim=-1).cpu())
    return torch.cat(embeds)


@torch.no_grad()
def embed_images_clip_processor(model, image_paths, batch_size=64):
    \"\"\"Reference only: CLIPProcessor's own resize and centre crop, as in the proof of concept.\"\"\"
    from PIL import Image

    model.eval()
    embeds = []
    for i in range(0, len(image_paths), batch_size):
        images = [Image.open(p).convert("RGB") for p in image_paths[i: i + batch_size]]
        inputs = processor(images=images, return_tensors="pt").to(DEVICE)
        feats = _as_embedding(model.get_image_features(**inputs))
        embeds.append(F.normalize(feats, dim=-1).cpu())
    return torch.cat(embeds)


@torch.no_grad()
def embed_texts(model, texts, batch_size=64):
    model.eval()
    embeds = []
    for i in range(0, len(texts), batch_size):
        inputs = tokenizer(texts[i: i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=CONTEXT_LENGTH).to(DEVICE)
        feats = _as_embedding(model.get_text_features(**inputs))
        embeds.append(F.normalize(feats, dim=-1).cpu())
    return torch.cat(embeds)"""

RECALL_MD = """## Evaluation

These are Furqan's two recall functions. Every caption is a query and every distinct image of the
split is the gallery. `Rank-k` is the percentage of captions whose target is among the k most
similar images: in the first function only the exact image counts, in the second any image of the
same person counts (the standard RSTPReid protocol, and the one the Parallax gate uses). The
image embedder is a parameter so the same functions also score the centre-crop reference."""

RECALL = """# with same person identified twice counts as miss
def recall_at_k_without_person_ID(model, test_df, ks=(1, 5, 10), image_embedder=embed_images):
    unique_imgs = test_df.drop_duplicates("image_path").reset_index(drop=True)
    img_embeds = image_embedder(model, unique_imgs["image_path"].tolist())
    path_to_idx = {p: i for i, p in enumerate(unique_imgs["image_path"])}

    txt_embeds = embed_texts(model, test_df["caption"].tolist())
    sims = txt_embeds @ img_embeds.T
    correct_idx = test_df["image_path"].map(path_to_idx).values

    results = {}
    for k in ks:
        topk = sims.topk(k, dim=1).indices
        hit = (topk == torch.tensor(correct_idx).unsqueeze(1)).any(dim=1)
        results[f"Rank-{k}"] = hit.float().mean().item() * 100
    return results


# with same person identified twice counts
def recall_at_k_id_with_person_ID(model, test_df, ks=(1, 5, 10), image_embedder=embed_images):
    unique_imgs = test_df.drop_duplicates("image_path").reset_index(drop=True)
    img_embeds = image_embedder(model, unique_imgs["image_path"].tolist())
    gallery_ids = torch.tensor(unique_imgs["person_id"].values)

    txt_embeds = embed_texts(model, test_df["caption"].tolist())
    query_ids = torch.tensor(test_df["person_id"].values)

    sims = txt_embeds @ img_embeds.T
    results = {}
    for k in ks:
        topk = sims.topk(k, dim=1).indices
        hit = (gallery_ids[topk] == query_ids.unsqueeze(1)).any(dim=1)
        results[f"Rank-{k}"] = hit.float().mean().item() * 100
    return results


def as_fractions(scores):
    return {f"rank{k.split('-')[1]}": round(v / 100, 4) for k, v in scores.items()}"""

BASELINE_MD = """## Zero-shot baseline

The pretrained checkpoint before any fine-tuning, scored with the runtime's stretch preprocessing
(the number fine-tuning has to beat) and, for reference, with `CLIPProcessor`'s centre crop."""

BASELINE = """baseline_model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
t0 = time.time()
baseline_exact = recall_at_k_without_person_ID(baseline_model, test_df)
baseline_id = recall_at_k_id_with_person_ID(baseline_model, test_df)
baseline_id_center_crop = recall_at_k_id_with_person_ID(baseline_model, test_df, image_embedder=embed_images_clip_processor)
print(f"zero-shot evaluation took {time.time() - t0:.0f} s")
print(pd.DataFrame(
    [baseline_exact, baseline_id, baseline_id_center_crop],
    index=["zero-shot, exact image (stretch)", "zero-shot, person ID (stretch)", "zero-shot, person ID (centre crop, reference)"],
).round(2))
del baseline_model
if DEVICE == "cuda":
    torch.cuda.empty_cache()"""

TRAIN_MD = """## Fine-tuning

The loss is Furqan's symmetric cross entropy over the batch similarity matrix. After every epoch
the person-ID Rank-1 on the validation split decides whether this epoch is the best so far; only
then are the weights saved. The test split is not looked at until training is over."""

TRAIN = """model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters")

generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(
    PersonTextDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=Collate(tokenizer),
    num_workers=NUM_WORKERS, generator=generator, persistent_workers=NUM_WORKERS > 0,
)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


def clip_contrastive_loss(logits_per_image):
    n = logits_per_image.shape[0]
    labels = torch.arange(n, device=logits_per_image.device)
    loss_i2t = F.cross_entropy(logits_per_image, labels)
    loss_t2i = F.cross_entropy(logits_per_image.T, labels)
    return (loss_i2t + loss_t2i) / 2


def train_one_epoch(model, loader, optimizer):
    model.train()
    total = 0.0
    for step, batch in enumerate(loader):
        batch.pop("person_ids")
        batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
        loss = clip_contrastive_loss(model(**batch).logits_per_image)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        if step % 100 == 0:
            print(f"  step {step}/{len(loader)} loss {loss.item():.4f}", flush=True)
    return total / len(loader)


history = []
best_epoch, best_val = 0, -1.0
start = time.time()
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    avg_loss = train_one_epoch(model, train_loader, optimizer)
    val_id = recall_at_k_id_with_person_ID(model, val_df)
    seconds = time.time() - t0
    history.append({"epoch": epoch, "loss": round(avg_loss, 4), "val_person_id": as_fractions(val_id), "seconds": round(seconds)})
    improved = val_id["Rank-1"] > best_val
    if improved:
        best_epoch, best_val = epoch, val_id["Rank-1"]
        torch.save(model.state_dict(), BEST_PATH)
    print(f"Epoch {epoch}/{EPOCHS}, avg loss {avg_loss:.4f}, val person-ID Rank-1 {val_id['Rank-1']:.2f}, {seconds:.0f} s" + (", best so far, weights saved" if improved else ""), flush=True)
    elapsed = time.time() - start
    if epoch < EPOCHS and elapsed + seconds > TIME_BUDGET_HOURS * 3600:
        print(f"Stopping after epoch {epoch}: another epoch would pass the {TIME_BUDGET_HOURS} hour budget.")
        break
EPOCHS_RUN = len(history)
print(f"trained {EPOCHS_RUN} epochs in {(time.time() - start) / 60:.1f} min; best epoch {best_epoch} (val person-ID Rank-1 {best_val:.2f})")"""

TEST_MD = """## Test results

The best epoch's weights are loaded back and scored on the test split with both recall functions.
`METRICS` stores the numbers as fractions for the bundle; `rstpreid_test` (person ID, stretch) is
the headline that the Parallax gate also measures. `MIN_SCORE` is the 5th percentile of the cosine
similarity between validation captions and their own images, a starting point for the lowest
score the live search should show."""

TEST = """model.load_state_dict(torch.load(BEST_PATH, map_location=DEVICE))
model.eval()
ft_exact = recall_at_k_without_person_ID(model, test_df)
ft_id = recall_at_k_id_with_person_ID(model, test_df)
results = pd.DataFrame(
    [baseline_exact, ft_exact, baseline_id, ft_id],
    index=["baseline (exact image)", "fine-tuned (exact image)", "baseline (person ID)", "fine-tuned (person ID)"],
).round(2)
print(results)

with torch.no_grad():
    val_imgs = val_df.drop_duplicates("image_path").reset_index(drop=True)
    v_img = embed_images(model, val_imgs["image_path"].tolist())
    v_txt = embed_texts(model, val_df["caption"].tolist())
    idx = val_df["image_path"].map({p: i for i, p in enumerate(val_imgs["image_path"])}).values
    pos = (v_txt * v_img[torch.tensor(idx)]).sum(1).numpy()
MIN_SCORE = round(float(np.percentile(pos, 5)), 4)
print("MIN_SCORE (5th percentile of matched validation pairs):", MIN_SCORE)

METRICS = {
    "rstpreid_test": as_fractions(ft_id),
    "rstpreid_test_exact_image": as_fractions(ft_exact),
    "rstpreid_test_zero_shot": as_fractions(baseline_id),
    "rstpreid_test_zero_shot_exact_image": as_fractions(baseline_exact),
    "rstpreid_test_zero_shot_center_crop": as_fractions(baseline_id_center_crop),
}
print(json.dumps(METRICS, indent=2))
with open(os.path.join(WORK_DIR, "m3_metrics.json"), "w") as f:
    json.dump({"metrics": METRICS, "history": history, "best_epoch": best_epoch, "epochs_run": EPOCHS_RUN}, f, indent=2)"""

EXPORT_MD = """## Export the bundle

The settings below point the Parallax export cell at the fine-tuned Hugging Face model. The export
cell builds the image and text towers from `get_image_features` and `get_text_features`, saves the
tokenizer as `tokenizer.json`, checks that the runtime's zero-padded token ids give the same text
embeddings as the Hugging Face tokenizer, exports both towers to ONNX with a parity check, and
writes `bundle_search_text_image.zip`. It installs Parallax from the attached dataset
`tamkeensara/parallax-code`."""

EXPORT_SETTINGS = """HF_CLIP_MODEL = model
HF_TOKENIZER = tokenizer
CHECK_CAPTIONS = test_df["caption"].tolist()[:8]
BUNDLE_NAME = "clip-vitb32-rstpreid"
NOTEBOOK_NAME = "parallax_m3_search"
LICENCE = "OpenAI CLIP ViT-B/32 (MIT licence), fine-tuned on RSTPReid (research use only)"
TRAINING_INFO = {
    "base_model": MODEL_NAME,
    "dataset": "RSTPReid (train split, all 37,010 caption pairs)",
    "recipe": {"loss": "symmetric contrastive", "optimizer": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE, "epochs_planned": EPOCHS, "epochs_run": EPOCHS_RUN, "seed": SEED},
    "best_epoch": best_epoch,
    "selection": "validation person-ID Rank-1",
    "history": history,
    "resize_mode": RESIZE_MODE,
    "transformers": transformers.__version__,
    "torch": torch.__version__,
}"""


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def build() -> dict:
    cells = [
        _md(INTRO),
        _code(INSTALL),
        _code(CONFIG),
        _md(DATA_MD),
        _code(DATA),
        _md(PRE_MD),
        _code(_preprocess_source()),
        _code(DATASETS),
        _code(EMBED),
        _md(RECALL_MD),
        _code(RECALL),
        _md(BASELINE_MD),
        _code(BASELINE),
        _md(TRAIN_MD),
        _code(TRAIN),
        _md(TEST_MD),
        _code(TEST),
        _md(EXPORT_MD),
        _code(EXPORT_SETTINGS),
        _code(EXPORT_CELL.read_text(encoding="utf-8")),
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


# Version 2: the same data, split, evaluation and export, with a stronger training recipe. The baseline
# notebook above stays as Furqan's reference, so the two can be compared on the same test split.
V2_CONFIG = (("MODEL_NAME = \"openai/clip-vit-base-patch32\"", "MODEL_NAME = \"openai/clip-vit-base-patch16\""),
             ("EPOCHS = 10", "EPOCHS = 15"), ("LR = 1e-6", "LR = 1e-5"), ("TIME_BUDGET_HOURS = 2.5", "TIME_BUDGET_HOURS = 5.0"),
             ("m3_clip_rstpreid_best_state_dict.pt", "m3_clip_b16_rstpreid_best_state_dict.pt"))

V2_TRAIN = (
    ("""optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


def clip_contrastive_loss(logits_per_image):
    n = logits_per_image.shape[0]
    labels = torch.arange(n, device=logits_per_image.device)
    loss_i2t = F.cross_entropy(logits_per_image, labels)
    loss_t2i = F.cross_entropy(logits_per_image.T, labels)
    return (loss_i2t + loss_t2i) / 2
""", """optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
total_steps = EPOCHS * len(train_loader)
warmup_steps = max(1, int(0.05 * total_steps))
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.5 * (1 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps))),
)
scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == "cuda")


def clip_contrastive_loss(logits_per_image, person_ids):
    # Two captions or two images of the same person in one batch are not negatives of each other.
    # Their off-diagonal scores are removed, so the loss never pushes a person away from themselves.
    n = logits_per_image.shape[0]
    labels = torch.arange(n, device=logits_per_image.device)
    same = (person_ids[:, None] == person_ids[None, :]) & ~torch.eye(n, dtype=torch.bool, device=logits_per_image.device)
    logits = logits_per_image.float().masked_fill(same, float("-inf"))
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
"""),
    ("""        batch.pop("person_ids")
        batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
        loss = clip_contrastive_loss(model(**batch).logits_per_image)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
""", """        person_ids = batch.pop("person_ids").to(DEVICE)
        batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            logits = model(**batch).logits_per_image
        loss = clip_contrastive_loss(logits, person_ids)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
"""),
)

V2_EXPORT = (("BUNDLE_NAME = \"clip-vitb32-rstpreid\"", "BUNDLE_NAME = \"clip-vitb16-rstpreid-v2\""),
             ("NOTEBOOK_NAME = \"parallax_m3_search\"", "NOTEBOOK_NAME = \"parallax_m3_search_v2\""),
             ("OpenAI CLIP ViT-B/32 (MIT licence)", "OpenAI CLIP ViT-B/16 (MIT licence)"),
             ("\"loss\": \"symmetric contrastive\", \"optimizer\": \"AdamW\"",
              "\"loss\": \"symmetric contrastive, same person pairs masked\", \"optimizer\": \"AdamW, 5 percent warm-up, cosine decay, fp16\""))


def _swap(src: str, pairs) -> str:
    for old, new in pairs:
        if old not in src:
            raise ValueError(f"v2 swap target not found: {old[:60]!r}")
        src = src.replace(old, new, 1)
    return src


def build_v2() -> dict:
    nb = build()
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        new = src
        if cell["cell_type"] == "markdown" and src.startswith("# Parallax Module 3"):
            new = src.replace("# Parallax Module 3: text-to-person search on RSTPReid", "# Parallax Module 3, version 2: text-to-person search on RSTPReid", 1)
            new += ("\n\n**Version 2.** CLIP ViT-B/16, learning rate 1e-5 with a 5 percent warm-up and cosine decay, fp16, 15 epochs, and a "
                    "loss that does not treat two samples of the same person in a batch as negatives. Data, split and evaluation are the "
                    "same as the baseline notebook, so the two scores compare directly.")
        elif cell["cell_type"] == "code" and "MODEL_NAME = " in src and "BATCH_SIZE" in src and "LR = " in src:
            new = _swap(src, V2_CONFIG)
        elif cell["cell_type"] == "code" and "clip_contrastive_loss" in src and "train_one_epoch" in src:
            new = _swap(src, V2_TRAIN)
            new = "import math\n\n" + new
        elif cell["cell_type"] == "code" and "BUNDLE_NAME = " in src and "TRAINING_INFO" in src:
            new = _swap(src, V2_EXPORT)
        if new != src:
            cell["source"] = new.splitlines(keepends=True)
    return nb


def render(nb: dict) -> str:
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    NOTEBOOK.write_text(render(build()), encoding="utf-8")
    print("wrote", NOTEBOOK)
    NOTEBOOK_V2.write_text(render(build_v2()), encoding="utf-8")
    print("wrote", NOTEBOOK_V2)
