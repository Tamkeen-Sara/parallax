"""C9: a pedestrian attribute model on PA-100K, on a Kaggle GPU.

The target is the strong baseline of Jia et al. ("Rethinking of Pedestrian Attribute Recognition: A
Reliable Evaluation under Zero-Shot Pedestrian Identity Setting", arXiv 2107.03576): ResNet-50 at 256
by 128, which reports mA 80.38 on PA-100K. Its reference code carries no licence, so this is a
reimplementation from the paper and nothing from that repository is copied.

Recipe, as the paper describes it: an ImageNet ResNet-50, global average pooling and one linear layer
with an output per attribute; binary cross-entropy weighted per attribute by the positive rate r in
training (a positive label weighs exp(1 - r), a negative one exp(r)); Adam with weight decay 5e-4;
the learning rate divided by 10 after 4 epochs without a better validation mA; 30 epochs, batch 64;
horizontal flip, padding and random crop for augmentation. One choice the paper leaves open is made
here: the backbone learns at a tenth of the head's rate of 1e-3.

PA-100K (CC BY 4.0) uses its official split of 80,000 training, 10,000 validation and 10,000 test
images. The test set is scored once, with the model of the best validation epoch. Metrics: mA, the
mean over attributes of the average of the true positive and true negative rates, and the example
based accuracy, precision, recall and F1, at a threshold of 0.5.

PA-100K has Hat (head covering) and LongCoat (outer layer) but no face covering, so the face covering
head needs other data later. PA-100K is public; nothing from campus footage is involved.

    python scripts/kaggle_c9_pa100k.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CELL = r'''import glob, json, os, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torchvision
from scipy.io import loadmat
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

T0 = time.time()
def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)

torch.manual_seed(0); np.random.seed(0)
dev = torch.device("cuda")
ann_path = next(iter(glob.glob("/kaggle/input/**/annotation.mat", recursive=True)))
ann = loadmat(ann_path)
names = [str(a[0][0]) for a in ann["attributes"]]
def split(k):
    files = [str(f[0][0]) for f in ann[f"{k}_images_name"]]
    return files, ann[f"{k}_label"].astype(np.float32)
tr_f, tr_y = split("train"); va_f, va_y = split("val"); te_f, te_y = split("test")
some = tr_f[0]
img_dir = Path(next(iter(glob.glob(f"/kaggle/input/**/{some}", recursive=True)))).parent
log(f"{len(names)} attributes, {len(tr_f)} / {len(va_f)} / {len(te_f)} images, images in {img_dir}")

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = T.Compose([T.Resize((256, 128)), T.Pad(10), T.RandomCrop((256, 128)), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
test_tf = T.Compose([T.Resize((256, 128)), T.ToTensor(), T.Normalize(MEAN, STD)])

class PA(Dataset):
    def __init__(self, files, y, tf): self.f, self.y, self.tf = files, y, tf
    def __len__(self): return len(self.f)
    def __getitem__(self, i):
        return self.tf(Image.open(img_dir / self.f[i]).convert("RGB")), self.y[i]

workers = min(8, os.cpu_count() or 2)
tr_dl = DataLoader(PA(tr_f, tr_y, train_tf), batch_size=64, shuffle=True, num_workers=workers, drop_last=True, pin_memory=True, persistent_workers=True)
va_dl = DataLoader(PA(va_f, va_y, test_tf), batch_size=256, num_workers=workers, pin_memory=True)
te_dl = DataLoader(PA(te_f, te_y, test_tf), batch_size=256, num_workers=workers, pin_memory=True)

net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
net.fc = nn.Linear(2048, len(names))
net = net.to(dev)
rate = torch.from_numpy(tr_y.mean(0)).to(dev)
w_pos, w_neg = torch.exp(1 - rate), torch.exp(rate)
def loss_fn(logits, y):
    w = y * w_pos + (1 - y) * w_neg
    return nn.functional.binary_cross_entropy_with_logits(logits, y, weight=w)

head = list(net.fc.parameters()); head_ids = {id(p) for p in head}
opt = torch.optim.Adam([{"params": [p for p in net.parameters() if id(p) not in head_ids], "lr": 1e-4},
                        {"params": head, "lr": 1e-3}], weight_decay=5e-4)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=4)
scaler = torch.cuda.amp.GradScaler()

@torch.no_grad()
def predict(dl):
    net.eval(); out = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.sigmoid(net(x.to(dev, non_blocking=True)).float()).cpu())
    return torch.cat(out).numpy()

def metrics(p, y, th=0.5):
    pr = (p >= th).astype(np.float32)
    tp, tn = (pr * y).sum(0), ((1 - pr) * (1 - y)).sum(0)
    pos, neg = y.sum(0), (1 - y).sum(0)
    per_attr = 0.5 * (tp / np.maximum(pos, 1) + tn / np.maximum(neg, 1))
    inter = (pr * y).sum(1); union = ((pr + y) > 0).sum(1)
    acc = np.where(union > 0, inter / np.maximum(union, 1), 1.0).mean()
    prec = np.where(pr.sum(1) > 0, inter / np.maximum(pr.sum(1), 1), 0.0).mean()
    rec = np.where(y.sum(1) > 0, inter / np.maximum(y.sum(1), 1), 0.0).mean()
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"mA": float(per_attr.mean()), "accuracy": float(acc), "precision": float(prec), "recall": float(rec), "f1": float(f1),
            "per_attribute_mA": {n: round(float(v), 4) for n, v in zip(names, per_attr)}}

best, best_ep, history = -1.0, -1, []
for ep in range(30):
    net.train(); tot, n = 0.0, 0
    for x, y in tr_dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = net(x)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += float(loss) * len(x); n += len(x)
    m = metrics(predict(va_dl), va_y)
    sched.step(m["mA"])
    history.append({"epoch": ep + 1, "loss": round(tot / n, 4), "val_mA": round(m["mA"], 4), "val_f1": round(m["f1"], 4), "lr_head": opt.param_groups[1]["lr"]})
    log(f"epoch {ep + 1}: loss {tot / n:.4f}, val mA {m['mA']:.4f}, val F1 {m['f1']:.4f}")
    if m["mA"] > best:
        best, best_ep = m["mA"], ep + 1
        torch.save(net.state_dict(), "/kaggle/working/c9_best.pt")

net.load_state_dict(torch.load("/kaggle/working/c9_best.pt"))
test = metrics(predict(te_dl), te_y)
result = {
    "benchmark": "PA-100K official split, 80,000 / 10,000 / 10,000, threshold 0.5",
    "model": "ResNet-50 (ImageNet) at 256 by 128, one linear head, weighted BCE, reimplemented from the paper",
    "paper": {"mA": 0.8038, "accuracy": 0.7858, "precision": 0.8709, "recall": 0.8701, "f1": 0.8705,
              "source": "Jia et al., arXiv 2107.03576, strong baseline ResNet-50 on PA-100K"},
    "best_val_epoch": best_ep, "best_val_mA": round(best, 4),
    "test": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in test.items()},
    "head_covering_and_outer_layer": {k: test["per_attribute_mA"].get(k) for k in ("Hat", "LongCoat")},
    "attributes": names, "history": history, "minutes": round((time.time() - T0) / 60, 1),
}
Path("/kaggle/working/c9_pa100k.json").write_text(json.dumps(result, indent=2))
print(json.dumps({k: result[k] for k in ("best_val_epoch", "best_val_mA", "head_covering_and_outer_layer")}, indent=2))
print(json.dumps({k: v for k, v in result["test"].items() if k != "per_attribute_mA"}, indent=2))
'''


def notebook() -> dict:
    return {
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [{"cell_type": "code", "execution_count": None, "id": "c9-pa100k", "metadata": {}, "outputs": [], "source": CELL}],
    }


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pa100k", default="yuulind/pa-100k")
    ap.add_argument("--slug", default="tamkeensara/c9-pa100k-attributes")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)
    work = Path("runs/kaggle") / a.slug.split("/")[-1]
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / f"{a.slug.split('/')[-1]}.ipynb"
    nb_path.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    print(f"notebook {nb_path}")
    if a.no_wait:
        return 0
    rec = kr.run_notebook(nb_path, datasets=[a.pa100k], gpu=True, internet=True, out=work, slug=a.slug,
                          file_pattern=r"\.json$|\.log$", on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
