"""Module 3 attribute filters (Phase A M3, C9): a promoted search/attributes bundle scores each
tracklet, and a search for "hat" or "long coat" keeps only the people the model marks with it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from parallax.core.bundle import export_bundle  # noqa: E402
from parallax.modules.base import TrackletData  # noqa: E402
from parallax.modules.search.attributes import attribute_filter, parse_attributes  # noqa: E402
from parallax.modules.search.module import SearchModule  # noqa: E402
from tests.test_annotation_engine import make_ctx  # noqa: E402

TERMS = {"Hat": "hat", "LongCoat": "long coat"}


def tiny_attribute_bundle(tmp: Path) -> Path:
    """An ONNX model whose three outputs are the sigmoid of the mean red, green and blue value of
    the normalised crop: a red crop is a "Hat", a green crop a "LongCoat". The third output stands
    for an attribute the bundle does not offer to search."""
    from onnx import TensorProto, helper

    nodes = [helper.make_node("ReduceMean", ["image"], ["m"], axes=[2, 3], keepdims=0), helper.make_node("Sigmoid", ["m"], ["probs"])]
    graph = helper.make_graph(nodes, "attrs", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [None, 3, 256, 128])],
                              [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [None, 3])])
    path = tmp / "attributes.onnx"
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8  # readable by every onnxruntime the platform supports
    onnx.save(model, path)
    return export_bundle(tmp / "b", "search", "attributes", "tiny-attributes", {"attributes.onnx": path},
                         io={"model": "attributes.onnx", "input": "image", "attributes": ["Hat", "LongCoat", "Female"], "search_attributes": TERMS},
                         preprocess={"input_size": [256, 128], "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "resize_mode": "stretch"},
                         calibration={"thresholds": {"Hat": 0.6, "LongCoat": 0.6}}, licence_tag="research", make_zip=False)


def crop(bgr) -> np.ndarray:
    img = np.zeros((160, 64, 3), np.uint8)
    img[:] = bgr
    return img


class Rec:
    def __init__(self, tid: str, cam: str, ts: float):
        self.tracklet_id, self.camera_id, self.start_ts = tid, cam, ts

    def model_dump(self, mode: str = "json") -> dict:
        return {"tracklet_id": self.tracklet_id, "camera_id": self.camera_id, "start_ts": self.start_ts, "end_ts": self.start_ts + 5}


@pytest.fixture()
def module(tmp_path):
    ctx = make_ctx(tmp_path)
    m = ctx.registry.import_bundle(tiny_attribute_bundle(tmp_path))
    ctx.registry.promote("search", "attributes", m["version"])
    mod = SearchModule()
    mod.load(ctx)
    people = {"red": (30, 30, 200), "green": (40, 170, 40)}
    for i, (name, bgr) in enumerate(people.items()):
        t = TrackletData.__new__(TrackletData)
        t.record, t.crops = Rec(f"cam01:{name}", "cam01", 1_700_000_000.0 + i), [crop(bgr)] * 3
        mod.on_tracklet_closed(t)
    return mod


def test_the_query_words_choose_the_attributes_and_whole_words_only():
    assert parse_attributes("a man in a long coat and a hat", TERMS) == ["LongCoat", "Hat"]
    assert parse_attributes("someone with hats", TERMS) == ["Hat"]
    assert parse_attributes("that person near the coat rack", TERMS) == []


def test_a_hat_query_keeps_only_the_person_the_model_marks_with_a_hat(module):
    doc = module.ctx.store.get("tracklet", "cam01:red")
    assert set(doc["attributes"]["pedestrian"]) == {"Hat", "LongCoat"}  # Female is never stored for search
    out = module.search("person wearing a hat")
    assert [r["tracklet_id"] for r in out["results"]] == ["cam01:red"]
    assert "hat" in out["results"][0]["matched"]
    assert out["attribute_filters"]["applied"] == ["Hat"] and out["attribute_filters"]["thresholds"] == {"Hat": 0.6}
    assert [r["tracklet_id"] for r in module.search("anyone", attributes=["LongCoat"])["results"]] == ["cam01:green"]
    assert module.search("hat", attributes=["LongCoat"])["results"] == []


def test_without_the_bundle_an_attribute_filter_passes_nobody_and_says_why(tmp_path):
    assert attribute_filter({"attributes": {}}, ["Hat"], None) == (False, 0.0, [])
    mod = SearchModule()
    mod.load(make_ctx(tmp_path))
    out = mod.search("anyone", attributes=["Hat"])
    assert out["results"] == [] and "no search/attributes bundle" in out["attribute_filters"]["note"]


def test_gate_evaluator_scores_the_bundle_at_its_thresholds(tmp_path):
    """The PA-100K gate suite decides each search attribute at the bundle's threshold. Two red crops
    (one labelled with a hat, one not), a green crop with a long coat and a black crop with nothing
    give a hat precision of one half and a perfect long coat filter; Female is not scored."""
    import cv2
    from scipy.io import savemat

    from parallax.pipelines.evaluation.evaluators import search_attributes

    bundle = tiny_attribute_bundle(tmp_path)
    img = tmp_path / "pa" / "data"
    img.mkdir(parents=True)
    colours = [(0, 0, 255), (0, 0, 255), (0, 255, 0), (0, 0, 0)]
    names = [f"{i:06d}.jpg" for i in range(4)]
    for n, c in zip(names, colours):
        cv2.imwrite(str(img / n), crop(c))
    labels = np.array([[1, 0, 1], [0, 0, 0], [0, 1, 0], [0, 0, 1]])
    obj = np.empty((4, 1), dtype=object)
    for i, n in enumerate(names):
        obj[i, 0] = np.array([n])
    attrs = np.empty((3, 1), dtype=object)
    for i, a in enumerate(["Hat", "LongCoat", "Female"]):
        attrs[i, 0] = np.array([a])
    savemat(tmp_path / "pa" / "annotation.mat", {"test_images_name": obj, "test_label": labels, "attributes": attrs})
    suite = {"data": {"annotation": str(tmp_path / "pa" / "annotation.mat"), "images": str(img), "split": "test"}}
    out = search_attributes(None, suite, bundle)
    per = out["details"]["attributes"]
    assert set(per) == {"Hat", "LongCoat"}
    assert per["Hat"]["precision"] == 0.5 and per["Hat"]["recall"] == 1.0
    assert per["LongCoat"]["f1"] == 1.0
    assert out["details"]["uses_bundle"] is True
    assert abs(out["metrics"]["macro_f1"] - (2 / 3 + 1) / 2) < 1e-3
