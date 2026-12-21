"""Module 3 search: shared preprocessing, the training notebook, and the benchmark ranking."""

from __future__ import annotations

import importlib.util
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from parallax.modules.search.module import RESIZE_MODES, preprocess_crops

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "kaggle" / "parallax_m3_search.ipynb"
MEAN, STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "module3" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _person(h: int = 300, w: int = 100) -> np.ndarray:
    """A tall crop with a red head band, a blue torso and green feet."""
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 6] = (0, 0, 255)
    img[h // 6: 5 * h // 6] = (255, 0, 0)
    img[5 * h // 6:] = (0, 255, 0)
    return img


def test_stretch_keeps_head_and_feet_and_center_crop_cuts_them():
    crop = _person()
    s = preprocess_crops([crop], (224, 224), MEAN, STD, "stretch")
    c = preprocess_crops([crop], (224, 224), MEAN, STD, "center_crop")
    assert s.shape == c.shape == (1, 3, 224, 224) and s.dtype == np.float32
    red = lambda x, row: x[0, 0, row].mean() > x[0, 2, row].mean()  # noqa: E731, channel 0 is R after BGR to RGB
    assert red(s, 5), "stretch keeps the top of the crop"
    assert not red(c, 5), "centre crop of a tall crop starts below the head"
    rgb = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    np.testing.assert_allclose(s[0], ((rgb - np.array(MEAN, np.float32)) / np.array(STD, np.float32)).transpose(2, 0, 1), atol=1e-6)


def test_unknown_resize_mode_is_refused():
    with pytest.raises(ValueError):
        preprocess_crops([_person()], (224, 224), MEAN, STD, "letterbox")


def _cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return nb, [c for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_is_in_sync_with_builder_and_export_cell():
    build = _load_script("build_notebook")
    assert NOTEBOOK.read_text(encoding="utf-8") == build.render(build.build()), "regenerate with: python scripts/module3/build_notebook.py"
    nb, code = _cells()
    try:
        import nbformat

        nbformat.validate(nbformat.reads(NOTEBOOK.read_text(encoding="utf-8"), as_version=4))
    except ImportError:
        assert nb["nbformat"] == 4
    for c in code:
        compile("".join(c["source"]), "<cell>", "exec")
    assert "".join(code[-1]["source"]) == (REPO / "notebooks/kaggle/export_cell_module3.py").read_text(encoding="utf-8")
    src = "\n".join("".join(c["source"]) for c in code)
    assert 'RESIZE_MODE = "stretch"' in src and "INPUT_SIZE = [224, 224]" in src
    assert 'MODEL_NAME = "openai/clip-vit-base-patch32"' in src and "BATCH_SIZE = 64" in src and "MAX_TRAIN_SAMPLES = 37010" in src
    assert "HF_CLIP_MODEL = model" in src


def test_notebook_preprocessing_matches_runtime_pixels():
    _, code = _cells()
    cell = next("".join(c["source"]) for c in code if "def preprocess_crops" in "".join(c["source"]))
    ns = {"np": np, "cv2": cv2}
    exec(cell, ns)
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for h, w in [(300, 100), (97, 41), (50, 300)]]
    for mode in RESIZE_MODES:
        np.testing.assert_array_equal(ns["preprocess_crops"](crops, [224, 224], MEAN, STD, mode), preprocess_crops(crops, [224, 224], MEAN, STD, mode))


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory):
    """A small search bundle written by the real export cell, with a word-level tokenizer."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tmp = tmp_path_factory.mktemp("m3")
    words = ["[UNK]", "a", "man", "in", "white", "shirt", "red", "black"]
    tok = Tokenizer(WordLevel({w: i + 1 for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tmp / "tokenizer.json"))

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(500, 8)

        def forward(self, ids):
            return self.emb(ids).mean(1)

    torch.manual_seed(0)
    image = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, stride=4), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 8)).eval()
    ns = {"__name__": "__main__", "EXPORT_DIR": str(tmp), "image_encoder": image, "text_encoder": Text().eval(), "TOKENIZER_FILE": str(tmp / "tokenizer.json"), "INPUT_SIZE": [64, 32], "RESIZE_MODE": "center_crop"}
    exec(compile((REPO / "notebooks/kaggle/export_cell_module3.py").read_text(), "export_cell_module3.py", "exec"), ns)
    return tmp / "bundle_search_text_image"


def test_runtime_honours_resize_mode_from_manifest(tiny_bundle, tmp_path):
    from parallax.modules.search.module import OnnxTextImage

    m = json.loads((tiny_bundle / "manifest.json").read_text())
    assert m["preprocess"]["resize_mode"] == "center_crop"
    rt = OnnxTextImage(tiny_bundle)
    assert rt.resize_mode == "center_crop" and (rt.h, rt.w) == (64, 32)
    crop = _person()
    x = preprocess_crops([crop], (64, 32), rt.mean, rt.std, "center_crop")
    ref = rt.img.run(None, {rt.img.get_inputs()[0].name: x})[0]
    np.testing.assert_allclose(rt.embed_images([crop]), ref / np.linalg.norm(ref, axis=1, keepdims=True), atol=1e-5)

    # A bundle without resize_mode keeps the old behaviour (stretch); an unknown mode is refused.
    other = tmp_path / "b"
    shutil.copytree(tiny_bundle, other)
    del m["preprocess"]["resize_mode"]
    (other / "manifest.json").write_text(json.dumps(m))
    assert OnnxTextImage(other).resize_mode == "stretch"
    m["preprocess"]["resize_mode"] = "letterbox"
    (other / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        OnnxTextImage(other)


def test_runtime_truncates_long_queries(tiny_bundle):
    from parallax.modules.search.module import OnnxTextImage

    rt = OnnxTextImage(tiny_bundle)
    assert len(rt.tok.encode("a man in a white shirt " * 40).ids) == rt.ctx_len
    assert rt.embed_text("a man in a white shirt " * 40).shape == (8,)


def test_a_colour_named_in_the_query_still_filters_results_with_a_text_image_bundle(tiny_bundle, tmp_path):
    """A text-image bundle's own embedding space can miss an explicit colour word on footage far
    from what it was tuned on (real campus footage against a bundle trained on public data), so a
    named colour must still be checked against the tracklet's own stored colours and not only be
    left to the embedding's judgement. This bundle's embedding is untrained (random weights), so if
    the fix were missing every tracklet would come back regardless of colour."""
    from parallax.modules.base import TrackletData
    from parallax.modules.search.module import SearchModule
    from tests.test_annotation_engine import make_ctx
    from tests.test_search_attributes import Rec, crop

    ctx = make_ctx(tmp_path)
    m = ctx.registry.import_bundle(tiny_bundle)
    ctx.registry.promote("search", "text_image", m["version"])
    mod = SearchModule()
    mod.load(ctx)
    assert mod.text_image is not None

    people = {"white": (230, 230, 230), "black": (25, 25, 25)}
    for i, (name, bgr) in enumerate(people.items()):
        t = TrackletData.__new__(TrackletData)
        t.record, t.crops = Rec(f"cam01:{name}", "cam01", 1_700_000_000.0 + i), [crop(bgr)] * 3
        mod.on_tracklet_closed(t)

    out = mod.search("person in a white shirt")
    assert [r["tracklet_id"] for r in out["results"]] == ["cam01:white"]
    assert "white upper" in out["results"][0]["matched"]


def _fake_rstpreid(root: Path) -> Path:
    entries = []
    for pid in range(3):
        for n in range(2):
            name = f"{pid:04d}_c1_{n:04d}.jpg"
            entries.append({"id": pid, "img_path": name, "captions": [f"a man in a {['white', 'red', 'black'][pid]} shirt", "a man"], "split": "test" if pid < 2 else "train"})
    z = root / "rstpreid.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("data_captions.json", json.dumps(entries))
        for e in entries:
            ok, buf = cv2.imencode(".jpg", _person(60, 20))
            zf.writestr(f"imgs/{e['img_path']}", buf.tobytes())
    return z


def test_prepare_and_rank_gallery_feed_the_suite(tiny_bundle, tmp_path):
    prep = _load_script("prepare_rstpreid_test")
    stats = prep.prepare(_fake_rstpreid(tmp_path), tmp_path / "rstpreid")
    assert stats["images"] == 4 and stats["identities"] == 2 and stats["queries"] == 8
    q = [json.loads(line) for line in (tmp_path / "rstpreid/test_queries.jsonl").read_text().splitlines()]
    assert q[0]["positives"] == ["0000_c1_0000.jpg", "0000_c1_0001.jpg"]

    from parallax.modules.search import benchmark
    from parallax.pipelines.evaluation.evaluators import search_recall

    gallery = str(tmp_path / "rstpreid/test_gallery.jsonl")
    ranked = benchmark.rank_gallery(None, "a man in a white shirt", 3, bundle_dir=tiny_bundle, gallery=gallery)
    assert len(ranked) == 3 and ranked[0]["score"] >= ranked[-1]["score"]

    import os

    os.environ["PARALLAX_SEARCH_GALLERY"] = gallery
    try:
        suite = {"data": {"queries": str(tmp_path / "rstpreid/test_queries.jsonl"), "search_fn": "parallax.modules.search.benchmark.rank_gallery", "k": 10}}
        out = search_recall(None, suite, tiny_bundle)
    finally:
        del os.environ["PARALLAX_SEARCH_GALLERY"]
    assert out["details"]["uses_bundle"] is True and out["details"]["queries"] == 8
    # Four gallery images and k=10: every query finds its person somewhere in the list.
    assert out["metrics"]["recall_at_10"] == 1.0


def test_version_2_notebook_is_in_sync_and_uses_the_stronger_recipe():
    build = _load_script("build_notebook")
    path = REPO / "notebooks/kaggle/parallax_m3_search_v2.ipynb"
    assert path.read_text(encoding="utf-8") == build.render(build.build_v2()), "regenerate with: python scripts/module3/build_notebook.py"
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        compile("".join(c["source"]), "<cell>", "exec")
    src = "\n".join("".join(c["source"]) for c in code)
    assert "clip-vit-base-patch16" in src and "LR = 1e-5" in src and "masked_fill(same" in src
    assert 'BUNDLE_NAME = "clip-vitb16-rstpreid-v2"' in src
    # The export cell is unchanged, so the bundle format is the same as version 1.
    assert "".join(code[-1]["source"]) == (REPO / "notebooks/kaggle/export_cell_module3.py").read_text(encoding="utf-8")


def test_version_2_loss_does_not_push_a_person_away_from_themselves():
    import re

    import torch

    build = _load_script("build_notebook")
    cell = next(c for c in build.build_v2()["cells"] if c["cell_type"] == "code" and "masked_fill(same" in "".join(c["source"]))
    src = "".join(cell["source"])
    fn = re.search(r"def clip_contrastive_loss.*?\n(?=\n\n|\ndef )", src, re.S).group(0)
    ns = {"torch": torch, "F": torch.nn.functional}
    exec(fn, ns)  # noqa: S102 (test of notebook source)
    logits = torch.tensor([[5.0, 4.0, 0.0], [4.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    masked = ns["clip_contrastive_loss"](logits, torch.tensor([1, 1, 2]))
    plain = ns["clip_contrastive_loss"](logits, torch.tensor([1, 2, 3]))
    assert masked < plain  # two samples of person 1 are no longer each other's negatives
