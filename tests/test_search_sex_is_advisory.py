"""A word for a person's sex ("woman", "man") ranks a search and drops a person only when the
"Female" probability is clearly on the other side of its threshold, by ``search.sex_margin``.
The threshold is the untuned PA-100K default (CLAUDE.md, decision DEC-11, v0.6), unlike a
calibrated attire attribute such as a hat, so a person near it is kept."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from parallax.core.bundle import export_bundle  # noqa: E402
from parallax.modules.base import TrackletData  # noqa: E402
from parallax.modules.search.module import SearchModule  # noqa: E402
from tests.test_annotation_engine import make_ctx  # noqa: E402
from tests.test_search_attributes import Rec, crop  # noqa: E402

TERMS = {"Hat": "hat", "Female": "woman"}


def tiny_bundle_with_sex(tmp: Path) -> Path:
    """Same tiny model as test_search_attributes, but "woman" is a search term too: its mean blue
    value stands in for the model's "Female" probability, with no tuned threshold given, the same
    as the real bundle (its threshold falls back to the untuned PA-100K default of 0.5)."""
    from onnx import TensorProto, helper

    nodes = [helper.make_node("ReduceMean", ["image"], ["m"], axes=[2, 3], keepdims=0), helper.make_node("Sigmoid", ["m"], ["probs"])]
    graph = helper.make_graph(nodes, "attrs", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [None, 3, 256, 128])],
                              [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [None, 3])])
    path = tmp / "attributes.onnx"
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)
    return export_bundle(tmp / "b", "search", "attributes", "tiny-attributes-sex", {"attributes.onnx": path},
                         io={"model": "attributes.onnx", "input": "image", "attributes": ["Hat", "LongCoat", "Female"], "search_attributes": TERMS},
                         preprocess={"input_size": [256, 128], "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "resize_mode": "stretch"},
                         calibration={"thresholds": {"Hat": 0.6}}, licence_tag="research", make_zip=False)


@pytest.fixture()
def module(tmp_path):
    ctx = make_ctx(tmp_path)
    m = ctx.registry.import_bundle(tiny_bundle_with_sex(tmp_path))
    ctx.registry.promote("search", "attributes", m["version"])
    mod = SearchModule()
    mod.load(ctx)
    # Red stands for "Hat", blue for "Female": "high" clears both the tuned hat threshold and
    # the untuned 0.5 sex default, "low" clears neither.
    for i, (name, bgr) in enumerate({"high": (255, 0, 255), "low": (0, 0, 0)}.items()):
        t = TrackletData.__new__(TrackletData)
        t.record, t.crops = Rec(f"cam01:{name}", "cam01", 1_700_000_000.0 + i), [crop(bgr)] * 3
        mod.on_tracklet_closed(t)
    return mod


def test_the_untuned_sex_threshold_is_never_promoted_to_a_tuned_one(module):
    assert module.attributes.threshold("Female") == 0.5
    assert module.attributes.threshold("Hat") == 0.6


def test_a_clearly_other_sex_person_is_dropped_and_a_borderline_one_kept(module):
    low = module.ctx.store.get("tracklet", "cam01:low")
    p = low["attributes"]["pedestrian"]["Female"]
    assert p < 0.5 - module.ctx.settings.search.sex_margin  # clearly not "Female" by the model
    out = module.search("a woman")
    assert [r["tracklet_id"] for r in out["results"]] == ["cam01:high"]
    assert out["sex_filter"]["wanted"] == "female" and out["sex_filter"]["dropped"] == 1
    assert "less reliable" in out["sex_filter"]["note"]
    assert "woman" in out["results"][0]["matched"]
    # With a margin wider than the model's distance from the threshold, the same person is kept.
    module.ctx.settings.search.sex_margin = 0.49
    out = module.search("a woman")
    ids = [r["tracklet_id"] for r in out["results"]]
    assert set(ids) == {"cam01:high", "cam01:low"} and ids[0] == "cam01:high"


def test_a_man_query_drops_the_clear_woman(module):
    out = module.search("a man")
    assert [r["tracklet_id"] for r in out["results"]] == ["cam01:low"]


def test_a_tuned_attribute_still_gates_as_before(module):
    out = module.search("someone wearing a hat")
    assert [r["tracklet_id"] for r in out["results"]] == ["cam01:high"]
