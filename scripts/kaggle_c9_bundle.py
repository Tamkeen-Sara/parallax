"""Export the C9 attribute model as a ``search/attributes`` bundle, on a Kaggle CPU kernel.

The C9 run (``scripts/kaggle_c9_pa100k.py``) trained a ResNet-50 on PA-100K and kept its best
checkpoint, ``c9_best.pt``, in its output. This kernel attaches that output and the dataset, so no
GPU time is spent. It exports the model to ONNX and checks that the ONNX outputs match PyTorch. It
then scores the validation and test splits through the platform's own crop preprocessing
(``preprocess_crops``, stretch mode, BGR crops as OpenCV reads them), so the numbers describe what
the search module will see. For each attribute it picks the threshold with the best F1 on
validation and reports precision, recall and F1 at that threshold on test. The thresholds go in
``calibration.json``, the test numbers in ``eval.json``.

Only attire and carried object attributes are exported for search. Sex, age group and body
orientation are left out on purpose: Module 3 searches by what a person wears or carries, and
attire is a search attribute only, never an alert rule.

    python scripts/kaggle_c9_bundle.py            # then: parallax bundle import <zip> --promote
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The PA-100K attribute names that Module 3 may filter on, with the search term each one answers to.
SEARCH_ATTRIBUTES = {
    "Hat": "hat",
    "Glasses": "glasses",
    "HandBag": "handbag",
    "ShoulderBag": "shoulder bag",
    "Backpack": "backpack",
    "HoldObjectsInFront": "holding something",
    "ShortSleeve": "short sleeves",
    "LongSleeve": "long sleeves",
    "UpperStride": "striped top",
    "UpperLogo": "logo on top",
    "UpperPlaid": "plaid top",
    "LongCoat": "long coat",
    "Trousers": "trousers",
    "Shorts": "shorts",
    "Skirt&Dress": "skirt or dress",
    "boots": "boots",
}

CELL = r'''import glob, json, subprocess, sys, time
from pathlib import Path
T0 = time.time()
def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)
def pip(*a):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=True)
pip("--no-deps", sorted(glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))[-1])
pip("python-dotenv", "typer", "onnxruntime", "onnx")

import cv2, numpy as np, onnxruntime as ort, torch, torch.nn as nn, torchvision
from scipy.io import loadmat
from parallax.core.bundle import export_bundle
from parallax.modules.search.module import preprocess_crops

SEARCH = __SEARCH__
MEAN, STD, SIZE = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], [256, 128]
ann = loadmat(next(iter(glob.glob("/kaggle/input/**/annotation.mat", recursive=True))))
names = [str(a[0][0]) for a in ann["attributes"]]
def split(k):
    return [str(f[0][0]) for f in ann[f"{k}_images_name"]], ann[f"{k}_label"].astype(np.float32)
va_f, va_y = split("val"); te_f, te_y = split("test")
img_dir = Path(next(iter(glob.glob(f"/kaggle/input/**/{va_f[0]}", recursive=True)))).parent

net = torchvision.models.resnet50()
net.fc = nn.Linear(2048, len(names))
net.load_state_dict(torch.load(next(iter(glob.glob("/kaggle/input/**/c9_best.pt", recursive=True))), map_location="cpu"))
net.eval()
class Probs(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return torch.sigmoid(self.m(x))
# The wrapper is put in eval mode itself: export restores the wrapper's own mode afterwards, and a
# wrapper left in training mode would switch batch norm back to batch statistics for the check.
model = Probs(net).eval()
x0 = torch.randn(2, 3, *SIZE)
onnx_path = "/kaggle/working/attributes.onnx"
torch.onnx.export(model, x0, onnx_path, input_names=["image"], output_names=["probs"],
                  dynamic_axes={"image": {0: "n"}, "probs": {0: "n"}}, opset_version=17, dynamo=False)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
with torch.no_grad():
    parity = float(np.abs(sess.run(None, {"image": x0.numpy()})[0] - model.eval()(x0).numpy()).max())
log(f"ONNX exported, max difference from PyTorch {parity:.2e}")
assert parity < 1e-4

def score(files):
    out = []
    for i in range(0, len(files), 128):
        crops = [cv2.imread(str(img_dir / f)) for f in files[i:i + 128]]
        out.append(sess.run(None, {"image": preprocess_crops(crops, SIZE, MEAN, STD, "stretch")})[0])
    return np.concatenate(out)
pv = score(va_f); log("validation scored")
pt = score(te_f); log("test scored")

def prf(p, y, th):
    pr = p >= th
    tp = float((pr & (y > 0.5)).sum()); fp = float((pr & (y < 0.5)).sum()); fn = float((~pr & (y > 0.5)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
thresholds, per_attr = {}, {}
for name, term in SEARCH.items():
    j = names.index(name)
    th = float(max(grid, key=lambda t: prf(pv[:, j], va_y[:, j], t)[2]))
    p, r, f = prf(pt[:, j], te_y[:, j], th)
    pos = te_y[:, j] > 0.5
    ma = 0.5 * (float((pt[pos, j] >= th).mean()) + float((pt[~pos, j] < th).mean()))
    thresholds[name] = th
    per_attr[name] = {"term": term, "threshold": th, "test_precision": round(p, 4), "test_recall": round(r, 4),
                      "test_f1": round(f, 4), "test_mA": round(ma, 4), "test_positives": int(pos.sum())}
    log(f"{name}: threshold {th:.2f}, test precision {p:.3f}, recall {r:.3f}, F1 {f:.3f}")

mA_all = float(np.mean([0.5 * ((pt[te_y[:, j] > 0.5, j] >= 0.5).mean() + (pt[te_y[:, j] < 0.5, j] < 0.5).mean()) for j in range(len(names))]))
metrics = {"pa100k_test": {"mA_all_26_at_0.5": round(mA_all, 4), "per_attribute": per_attr},
           "onnx_parity_max_abs": parity}
zip_path = export_bundle(
    "/kaggle/working/bundle_search_attributes", "search", "attributes", "pa100k-resnet50-attributes",
    files={"attributes.onnx": onnx_path}, framework="onnx",
    io={"model": "attributes.onnx", "input": "image", "output": "probs", "attributes": names,
        "search_attributes": SEARCH},
    preprocess={"input_size": SIZE, "mean": MEAN, "std": STD, "resize_mode": "stretch", "colour": "BGR crops converted to RGB"},
    metrics=metrics, calibration={"thresholds": thresholds, "method": "best F1 on the PA-100K validation split"},
    training={"dataset": "PA-100K official split", "recipe": "ResNet-50 strong baseline (Jia et al.), weighted BCE, 30 epochs",
              "source_kernel": "tamkeensara/c9-pa100k-attributes"},
    licence={"data": "PA-100K, CC BY 4.0", "weights": "torchvision ResNet-50 ImageNet initialisation"},
    licence_tag="research",
    intended_use="Attribute filters in Module 3 person search: what a person wears or carries.",
    limitations="Trained on outdoor Chinese surveillance crops; Hat is the weakest attire attribute. No face covering attribute. Never an alert rule.",
)
Path("/kaggle/working/c9_bundle.json").write_text(json.dumps({"zip": str(zip_path), **metrics, "thresholds": thresholds}, indent=2))
log(f"bundle written to {zip_path}")
'''


def notebook() -> dict:
    cell = CELL.replace("__SEARCH__", json.dumps(SEARCH_ATTRIBUTES))
    return {
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [{"cell_type": "code", "execution_count": None, "id": "c9-bundle", "metadata": {}, "outputs": [], "source": cell}],
    }


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pa100k", default="yuulind/pa-100k")
    ap.add_argument("--trained", default="tamkeensara/c9-pa100k-attributes", help="the C9 run whose output holds c9_best.pt")
    ap.add_argument("--slug", default="tamkeensara/c9-attributes-bundle")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)
    work = Path("runs/kaggle") / a.slug.split("/")[-1]
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / f"{a.slug.split('/')[-1]}.ipynb"
    nb_path.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    print(f"notebook {nb_path}")
    if a.no_wait:
        return 0
    rec = kr.run_notebook(nb_path, datasets=[a.pa100k], kernel_sources=[a.trained], gpu=False, internet=True, out=work, slug=a.slug,
                          file_pattern=r"\.json$|\.zip$", on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
