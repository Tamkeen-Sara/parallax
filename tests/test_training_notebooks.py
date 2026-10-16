"""Kaggle notebook template, the paste-in export cells, and the project writing rules."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from parallax.core.bundle import load_manifest, validate_bundle
from parallax.pipelines.training.notebook import CONFIG_TAG, build_reid_notebook

REPO = Path(__file__).resolve().parents[1]
NB_DIR = REPO / "notebooks" / "kaggle"


def test_template_is_valid_and_in_sync_with_builder():
    path = NB_DIR / "parallax_reid_train.ipynb"
    nb = json.loads(path.read_text())
    try:
        import nbformat

        nbformat.validate(nbformat.reads(path.read_text(), as_version=4))
    except ImportError:
        assert nb["nbformat"] == 4
    built = build_reid_notebook((REPO / "configs/training/reid_clip.yaml").read_text())
    assert nb == built, "regenerate with: python -m parallax.pipelines.training.notebook"
    tags = [c["metadata"].get("tags", []) for c in nb["cells"]]
    assert sum(CONFIG_TAG in t for t in tags) == 1
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "<cell>", "exec")


def _run_cell(name: str, ns: dict) -> dict:
    code = (NB_DIR / name).read_text()
    exec(compile(code, name, "exec"), ns)
    return ns


def test_export_cell_module1(tmp_path):
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    fall_clf = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    ns = {
        "__name__": "__main__",
        "EXPORT_DIR": str(tmp_path),
        "fall_clf": fall_clf,
        "FALL_VAL_SCORES": fall_clf.predict_proba(X)[:, 1],
        "FALL_VAL_LABELS": y,
        "agg_probe": fall_clf,
        "AGG_THRESHOLD": 0.7,
    }
    _run_cell("export_cell_module1.py", ns)
    for comp in ("fall", "aggression"):
        d = tmp_path / f"bundle_anomaly_{comp}"
        assert validate_bundle(d) == []
        m = load_manifest(d)
        assert (m["module"], m["component"], m["framework"]) == ("anomaly", comp, "sklearn")
        assert {"features", "window_seconds"} <= set(m["io"])
        cal = json.loads((d / "calibration.json").read_text())
        assert {"threshold", "persistence_windows"} <= set(cal)


def test_export_cell_module2_existing(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    encoder = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, stride=2), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 32)).eval()
    rng = np.random.default_rng(0)
    pids = np.repeat(np.arange(6), 4)
    ns = {
        "__name__": "__main__",
        "EXPORT_DIR": str(tmp_path),
        "encoder": encoder,
        "INPUT_SIZE": [64, 32],
        "VAL_FEATS": rng.normal(size=(6, 32))[pids] + 0.3 * rng.normal(size=(24, 32)),
        "VAL_PIDS": pids,
        "VAL_CAMS": np.tile([1, 2, 1, 2], 6),
        "METRICS": {"market1501": {"rank1": 0.9, "mAP": 0.8}},
    }
    _run_cell("export_cell_module2_existing.py", ns)
    d = tmp_path / "bundle_reid_appearance"
    assert validate_bundle(d) == []
    m = load_manifest(d)
    assert m["io"] == {"input": "images", "output": "embeddings", "embedding_dim": 32}
    assert m["preprocess"]["input_size"] == [64, 32]
    cal = json.loads((d / "calibration.json").read_text())
    assert cal["tau_reject"] <= cal["tau_accept"]


def test_export_cell_module3(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(500, 16)

        def forward(self, ids):
            return self.emb(ids).mean(1)

    image = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, stride=4), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 16)).eval()
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    words = ["[UNK]", "red", "shirt", "shalwar", "kameez", "black", "backpack"]
    hf_tok = Tokenizer(WordLevel({w: i + 1 for i, w in enumerate(words)}, unk_token="[UNK]"))
    hf_tok.pre_tokenizer = Whitespace()
    tok = tmp_path / "tokenizer.json"
    hf_tok.save(str(tok))
    ns = {
        "__name__": "__main__",
        "EXPORT_DIR": str(tmp_path),
        "image_encoder": image,
        "text_encoder": Text().eval(),
        "TOKENIZER_FILE": str(tok),
        "INPUT_SIZE": [64, 64],
    }
    _run_cell("export_cell_module3.py", ns)
    d = tmp_path / "bundle_search_text_image"
    assert validate_bundle(d) == []
    m = load_manifest(d)
    assert set(m["files"]) == {"image.onnx", "text.onnx", "tokenizer.json"}
    assert m["io"]["embedding_dim"] == 16 and m["io"]["tokenizer"] == "tokenizer.json"
    assert m["io"]["tokenizer_type"] == "hf_tokenizers"
    assert m["preprocess"]["resize_mode"] == "stretch"
    assert json.loads((d / "calibration.json").read_text())["min_score"] == 0.2

    # The live search runtime loads the bundle and embeds both a query and a person crop.
    from parallax.modules.search.module import OnnxTextImage

    rt = OnnxTextImage(d)
    q = rt.embed_text("red shirt with a black backpack")
    imgs = rt.embed_images([np.zeros((128, 64, 3), np.uint8)])
    assert q.shape == (16,) and imgs.shape == (1, 16)
    assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-5


OWNED = [
    *sorted((REPO / "parallax/pipelines/training").rglob("*.py")),
    REPO / "parallax/cli/train_cmd.py",
    REPO / "parallax/cli/bundle_cmd.py",
    *sorted(NB_DIR.glob("*")),
    *sorted((REPO / "configs/training").glob("*")),
    *sorted((REPO / "tests").glob("test_training*.py")),
    *sorted((REPO / "tests").glob("test_bundle*.py")),
    REPO / "docs/TRAINING.md",
]
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\U0001F000-\U0001F2FF]")
_BANNER = re.compile(r"^\s*(?:#|//)?\s*([=#\-*_~])\1{4,}\s*$")


@pytest.mark.parametrize("path", [p for p in OWNED if p.is_file()], ids=lambda p: str(p.relative_to(REPO)))
def test_writing_rules(path):
    text = path.read_text(encoding="utf-8")
    assert chr(0x2014) not in text and chr(0x2013) not in text, "em or en dash found"
    assert not _EMOJI.search(text), "emoji found"
    banners = [ln for ln in text.splitlines() if _BANNER.match(ln)]
    assert not banners, f"decorative banner lines: {banners[:2]}"
