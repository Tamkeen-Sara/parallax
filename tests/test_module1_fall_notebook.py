"""The reproducible Module 1 fall notebook stays in sync with its builder and with the export cell."""

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks" / "kaggle" / "parallax_m1_fall.ipynb"


def _builder():
    spec = importlib.util.spec_from_file_location("build_fall_notebook", REPO / "scripts" / "module1" / "build_fall_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_notebook_is_in_sync_with_its_builder():
    assert NB.read_text(encoding="utf-8") == _builder().render(), "regenerate with: python scripts/module1/build_fall_notebook.py"


def test_cells_compile_and_the_export_cell_is_unchanged():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        compile(src, "<cell>", "exec")
    export = (REPO / "notebooks" / "kaggle" / "export_cell_module1.py").read_text(encoding="utf-8").rstrip("\n")
    assert code[-1] == export
    # Training features come from the same recipe file the bundle carries as features.py.
    assert any("from parallax.modules.anomaly.recipes.pose_window_v3 import frame_geometry, window_features" in c for c in code)
    # No Ultralytics model is used anywhere in the notebook.
    assert not any("ultralytics" in c.lower() or "yolo11" in c.lower() for c in code)


def test_pose_rate_matches_the_live_sample_rate():
    from parallax.core.config import Settings

    nb = json.loads(NB.read_text(encoding="utf-8"))
    cfg_cell = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "CFG = {" in "".join(c["source"]))
    assert f'"pose_fps": {Settings().perception.sample_fps}' in cfg_cell
