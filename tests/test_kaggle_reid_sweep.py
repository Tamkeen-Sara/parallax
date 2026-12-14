"""The Module 2 settings sweep on Kaggle: variants are read as written and the notebook carries them."""

import json

import pytest

from scripts.kaggle_reid_sweep import notebook, parse_variants


def test_variants_keep_their_order_and_settings():
    v = parse_variants(["base=", "strict=reid.calibration_wrong_cost=8,reid.clean_max_occlusion=0.1"])
    assert list(v) == ["base", "strict"]
    assert v["base"] == [] and v["strict"] == ["reid.calibration_wrong_cost=8", "reid.clean_max_occlusion=0.1"]
    with pytest.raises(SystemExit):
        parse_variants(["a=", "a=reid.x=1"])


def test_the_notebook_writes_the_lab_files_and_runs_the_first_variant_alone():
    nb = notebook({"scripts/module2/reid_lab.py": "print(1)"}, {"base": [], "cost8": ["reid.calibration_wrong_cost=8"]}, "c.pkl", "o/bundles")
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert json.dumps({"base": [], "cost8": ["reid.calibration_wrong_cost=8"]}) in src
    assert "record=True" in src and "ThreadPoolExecutor(3)" in src
