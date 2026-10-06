"""The training extra must install everything a training run imports, since Kaggle installs only it."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_train_extra_covers_the_training_run():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    names = {d.split(">")[0].split("=")[0].split("[")[0].strip().lower() for d in extras["train"]}
    # torch and open_clip train the model, onnx exports it, onnxruntime checks the export,
    # scikit-learn fits the calibration.
    assert {"torch", "torchvision", "open_clip_torch", "onnx", "onnxruntime", "scikit-learn"} <= names
