# Parallax export cell for Module 1 (anomaly: fall and aggression).
#
# Paste this as the last cell of the Module 1 notebook (parallax_m1_v3.ipynb or its successor)
# and run it after training. It writes one bundle per component into /kaggle/working:
#   bundle_anomaly_fall.zip        anomaly/fall
#   bundle_anomaly_aggression.zip  anomaly/aggression (skipped when no aggression model exists)
# Import them on the workstation with: parallax bundle import <zip>
#
# Each _pick(...) line tries the listed variable names in order. If your notebook uses another
# name, put it first in the list, or replace the call with the variable itself.
#
# Fall (deployment classifier on pose-window features):
#   FALL_MODEL              fitted scikit-learn estimator with predict_proba (or decision_function).
#   FALL_FEATURES           name of the feature recipe the runtime must reproduce, for example
#                           "pose-window-v3". Change the name whenever the recipe changes.
#   FALL_WINDOW_SECONDS     window length in seconds (2.0 in v3).
#   FALL_THRESHOLD          the frozen alert threshold on the classifier score. If absent, it is
#                           chosen by maximum F1 on FALL_VAL_SCORES and FALL_VAL_LABELS.
#   FALL_PERSISTENCE        consecutive windows above threshold before an alert (2 in v3).
#   FALL_METRICS            numbers the notebook printed, for example {"le2i_cv": {"f1": 0.9}}.
#
# Aggression (UCF head ensemble or the SigLIP 2 probe):
#   AGG_MODEL               a scikit-learn estimator (the probe), or a torch.nn.Module (the head),
#                           which is exported to ONNX with AGG_INPUT_SHAPE (without the batch axis).
#   AGG_FEATURES, AGG_WINDOW_SECONDS, AGG_THRESHOLD, AGG_PERSISTENCE, AGG_METRICS as for fall.
import json
import os
import subprocess
import sys

try:
    import parallax  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/Tamkeen-Sara/parallax"], check=True)

import joblib
import numpy as np

from parallax.core.bundle import export_bundle


def _pick(*names, default=None, required=True):
    for n in names:
        if n in globals() and globals()[n] is not None:
            return globals()[n]
    if not required:
        return default
    raise NameError(f"none of {names} is defined in this notebook; edit the export cell to point at your variable")


def _max_f1_threshold(scores, labels):
    """Threshold on scores that maximises F1 on validation data, matching the v3 notebook's rule."""
    scores, labels = np.asarray(scores, float), np.asarray(labels).astype(bool)
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(scores):
        pred = scores >= t
        tp = float((pred & labels).sum())
        f1 = 2 * tp / max(1.0, pred.sum() + labels.sum())
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def _save_model(model, stem, input_shape=None):
    """Save a scikit-learn model with joblib, or a torch module as ONNX. Returns (file name, path, framework)."""
    if hasattr(model, "predict_proba") or hasattr(model, "decision_function") or hasattr(model, "predict"):
        path = os.path.join(OUT_DIR, f"{stem}.joblib")
        joblib.dump(model, path)
        return "model.joblib", path, "sklearn"
    import torch

    if isinstance(model, torch.nn.Module):
        if not input_shape:
            raise ValueError(f"{stem}: a torch model needs an input shape without the batch axis, for example [64]")
        import warnings

        path = os.path.join(OUT_DIR, f"{stem}.onnx")
        model = model.cpu().float().eval()
        kwargs = dict(input_names=["features"], output_names=["scores"], dynamic_axes={"features": {0: "batch"}, "scores": {0: "batch"}}, opset_version=17)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                torch.onnx.export(model, torch.randn(2, *input_shape), path, dynamo=False, **kwargs)
            except TypeError:
                torch.onnx.export(model, torch.randn(2, *input_shape), path, **kwargs)
        return "model.onnx", path, "onnx"
    raise TypeError(f"{stem}: cannot export a {type(model).__name__}; expected a scikit-learn estimator or a torch.nn.Module")


def _export(component, model, features, window_seconds, threshold, persistence, metrics, input_shape=None, feature_names=None):
    fname, path, framework = _save_model(model, f"anomaly_{component}", input_shape)
    io = {"features": features, "window_seconds": float(window_seconds)}
    if framework == "onnx":
        io.update({"input": "features", "output": "scores"})
    if feature_names is not None:
        io["feature_names"] = list(feature_names)
    zip_path = export_bundle(
        out_dir=os.path.join(OUT_DIR, f"bundle_anomaly_{component}"),
        module="anomaly",
        component=component,
        name=f"{component}-{features}",
        files={fname: path},
        framework=framework,
        io=io,
        metrics=metrics or {},
        calibration={"threshold": float(threshold), "persistence_windows": int(persistence)},
        training={"notebook": NOTEBOOK, "platform": "kaggle" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "local"},
        licence={"data": "Research datasets, research use only"},
    )
    print(f"anomaly/{component}: {zip_path} (threshold {float(threshold):.4f}, persistence {int(persistence)})")
    return zip_path


OUT_DIR = _pick("EXPORT_DIR", default=next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), "."), required=False)
NOTEBOOK = _pick("NOTEBOOK_NAME", default="parallax_m1_v3", required=False)

# Fall
FALL_MODEL = _pick("FALL_MODEL", "fall_clf", "fall_model", "deploy_fall_clf")
FALL_THRESHOLD = _pick("FALL_THRESHOLD", "fall_threshold", default=None, required=False)
if FALL_THRESHOLD is None:
    FALL_THRESHOLD, f1 = _max_f1_threshold(_pick("FALL_VAL_SCORES"), _pick("FALL_VAL_LABELS"))
    print(f"fall threshold chosen by max F1 on validation: {FALL_THRESHOLD:.4f} (F1 {f1:.3f})")
fall_zip = _export(
    "fall",
    FALL_MODEL,
    _pick("FALL_FEATURES", default="pose-window-v3", required=False),
    _pick("FALL_WINDOW_SECONDS", "WINDOW_SECONDS", default=2.0, required=False),
    FALL_THRESHOLD,
    _pick("FALL_PERSISTENCE", "PERSISTENCE_WINDOWS", default=2, required=False),
    _pick("FALL_METRICS", default={}, required=False),
    feature_names=_pick("FALL_FEATURE_NAMES", default=None, required=False),
)

# Aggression (optional)
AGG_MODEL = _pick("AGG_MODEL", "aggression_model", "agg_probe", default=None, required=False)
if AGG_MODEL is None:
    print("no aggression model found (AGG_MODEL, aggression_model, agg_probe); skipping anomaly/aggression")
else:
    AGG_THRESHOLD = _pick("AGG_THRESHOLD", "aggression_threshold", default=None, required=False)
    if AGG_THRESHOLD is None:
        AGG_THRESHOLD, f1 = _max_f1_threshold(_pick("AGG_VAL_SCORES"), _pick("AGG_VAL_LABELS"))
        print(f"aggression threshold chosen by max F1 on validation: {AGG_THRESHOLD:.4f} (F1 {f1:.3f})")
    agg_zip = _export(
        "aggression",
        AGG_MODEL,
        _pick("AGG_FEATURES", default="siglip2-8f-meanabsdiff", required=False),
        _pick("AGG_WINDOW_SECONDS", default=8 / 3, required=False),
        AGG_THRESHOLD,
        _pick("AGG_PERSISTENCE", default=2, required=False),
        _pick("AGG_METRICS", default={}, required=False),
        input_shape=_pick("AGG_INPUT_SHAPE", default=None, required=False),
        feature_names=_pick("AGG_FEATURE_NAMES", default=None, required=False),
    )
print(json.dumps({"out_dir": OUT_DIR}, indent=2))
