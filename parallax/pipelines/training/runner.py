"""Entry point for every training run: ``train(config) -> path to bundle.zip``.

The same call runs inside a Kaggle notebook and on the lab workstation. It dispatches on the
config's ``module`` and ``component``. Module 2 appearance training is implemented here. The
anomaly (Module 1) and search (Module 3) owners train in their own notebooks and hand the
platform a bundle through the export cell or ``parallax bundle wrap``, so those keys raise a
``NotImplementedError`` that says exactly that.

This module does not import torch at import time.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional, Union

from parallax.pipelines.training.common import TrainResult
from parallax.pipelines.training.config import TrainConfig, load_config, load_config_dict

ConfigLike = Union[TrainConfig, str, Path, dict]

_ELSEWHERE = {
    "anomaly": (
        "Module 1 (anomaly) is trained by its owner in the Module 1 notebook, not by this package. "
        "Paste notebooks/kaggle/export_cell_module1.py at the end of that notebook to write a bundle, "
        "or wrap finished files with: parallax bundle wrap <spec.yaml> --out <dir>. See docs/TRAINING.md."
    ),
    "search": (
        "Module 3 (search) is trained by its owner in the Module 3 notebook, not by this package. "
        "Paste notebooks/kaggle/export_cell_module3.py at the end of that notebook to write a bundle, "
        "or wrap finished files with: parallax bundle wrap <spec.yaml> --out <dir>. See docs/TRAINING.md."
    ),
}


def as_config(config: ConfigLike, overrides: Optional[dict[str, Any]] = None) -> TrainConfig:
    if isinstance(config, TrainConfig):
        if overrides:
            return load_config_dict(config.model_dump(mode="json"), overrides)
        return config
    if isinstance(config, dict):
        return load_config_dict(config, overrides)
    return load_config(config, overrides)


def run_training(config: ConfigLike, overrides: Optional[dict[str, Any]] = None) -> TrainResult:
    """Train, evaluate, calibrate and export. Returns the full result record."""
    cfg = as_config(config, overrides)
    key = (cfg.module, cfg.component)
    if key == ("reid", "appearance"):
        try:
            from parallax.pipelines.training.reid.train import train_reid_appearance
        except ImportError as e:
            raise ImportError(
                f"training needs the training extras ({e}). Install them with: pip install 'parallax[train]'"
            ) from e
        return train_reid_appearance(cfg)
    if cfg.module in _ELSEWHERE:
        raise NotImplementedError(_ELSEWHERE[cfg.module])
    raise NotImplementedError(
        f"no trainer for {cfg.module}/{cfg.component} in this package. Implemented: reid/appearance. "
        "For other components, export a bundle from your notebook or use parallax bundle wrap."
    )


def train(config: ConfigLike, overrides: Optional[dict[str, Any]] = None) -> Path:
    """Run training and return the path to the bundle zip (``<output_dir>/bundle.zip``)."""
    return Path(run_training(config, overrides).bundle_path)


def record_training_run(ctx, result: TrainResult, backend: str = "local", actor: str = "trainer", extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Write a ``training_run`` document to the store and a matching record to the event log."""
    doc = {
        "run_id": result.run_id,
        "module": result.module,
        "component": result.component,
        "version": result.version,
        "bundle_path": result.bundle_path,
        "config_hash": result.config_hash,
        "backend": backend,
        "metrics": result.metrics,
        "calibration": result.calibration,
        "timings": result.timings,
        "training": {k: v for k, v in result.training.items() if k != "history"},
        "finished_at": time.time(),
        **(extra or {}),
    }
    ctx.store.put("training_run", result.run_id, doc, ts=doc["finished_at"], status="completed")
    ctx.log.append(
        "training_run",
        actor=actor,
        payload={
            "run_id": result.run_id,
            "key": f"{result.module}/{result.component}",
            "version": result.version,
            "config_hash": result.config_hash,
            "backend": backend,
            "bundle_path": result.bundle_path,
            "metrics": result.metrics,
        },
    )
    return doc
