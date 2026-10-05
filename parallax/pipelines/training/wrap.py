"""``parallax bundle wrap``: turn loose model files into a valid bundle.

Use this when a notebook already finished and cannot be rerun with the export cell. Download
its weight files, write a small YAML spec next to them, and wrap::

    module: anomaly
    component: fall
    name: le2i-urfall-pose-window
    framework: sklearn            # optional, inferred from file extensions when left out
    files:
      model.joblib: fall_classifier.joblib     # bundle name: path relative to this spec file
    io: {features: pose-window-v3, window_seconds: 2.0}
    calibration: {threshold: 0.62, persistence_windows: 2}
    metrics: {le2i: {f1: 0.91}}
    training: {datasets: [{name: le2i}, {name: urfall}], notebook: parallax_m1_v3}

Accepted inputs are ONNX (``.onnx``), scikit-learn pickles (``.joblib``, ``.pkl``), NumPy
arrays (``.npy``, ``.npz``) and TorchScript (``.pt``, ``.ts``). Two conversions to ONNX are
done when asked with ``convert``, and only because they are mechanical:

* TorchScript to ONNX, given an input shape (from ``convert.input_shape`` or, for image
  models, ``preprocess.input_size``).
* A plain state dict to ONNX, only when ``convert.builder`` names a function
  (``package.module:function``) that returns the matching ``torch.nn.Module``.

Anything more involved belongs in the notebook, where the model class is defined.
"""

from __future__ import annotations

import importlib
import tempfile
from pathlib import Path
from typing import Any, Optional

import yaml

from parallax.core.bundle import KNOWN_COMPONENTS, BundleError, export_bundle

# What the runtime adapters read, from docs/CONTRACTS.md section 2. Missing keys are warnings,
# not errors, because validate_bundle in core is the authority on hard requirements.
EXPECTED: dict[str, dict[str, list[str]]] = {
    "reid/appearance": {"io": ["input", "output", "embedding_dim"], "preprocess": ["input_size", "mean", "std", "color"], "calibration": ["tau_accept", "tau_reject", "margin_ambiguous"]},
    "reid/gait": {"io": ["input", "output", "embedding_dim", "sequence_length", "keypoint_format"], "preprocess": [], "calibration": ["gait_tau"]},
    "search/text_image": {"io": ["image_model", "text_model", "tokenizer", "embedding_dim"], "preprocess": ["input_size", "mean", "std"], "calibration": ["min_score"]},
    "anomaly/fall": {"io": ["features", "window_seconds"], "preprocess": [], "calibration": ["threshold", "persistence_windows"]},
    "anomaly/aggression": {"io": ["features", "window_seconds"], "preprocess": [], "calibration": ["threshold", "persistence_windows"]},
}

_EXT_FRAMEWORK = {".onnx": "onnx", ".joblib": "sklearn", ".pkl": "sklearn", ".npy": "numpy", ".npz": "numpy", ".pt": "torchscript", ".ts": "torchscript"}
_AUX_EXTS = {".json", ".txt", ".model", ".yaml", ".yml", ".vocab", ".bpe", ".gz", ".csv"}


def contract_warnings(module: str, component: str, io: dict, preprocess: dict, calibration: dict) -> list[str]:
    exp = EXPECTED.get(f"{module}/{component}")
    if not exp:
        return []
    out = []
    for section, have in (("io", io), ("preprocess", preprocess), ("calibration", calibration)):
        for k in exp[section]:
            if k not in (have or {}):
                out.append(f"{section}.{k} is expected by the {module}/{component} runtime adapter but is missing")
    return out


def infer_framework(files: dict[str, Path]) -> str:
    kinds = {_EXT_FRAMEWORK[p.suffix.lower()] for p in files.values() if p.suffix.lower() in _EXT_FRAMEWORK}
    if not kinds:
        raise BundleError("cannot infer the framework from the file extensions; set framework in the spec")
    if len(kinds) > 1:
        raise BundleError(f"files mix frameworks {sorted(kinds)}; set framework in the spec")
    return kinds.pop()


def check_file(path: Path, framework: str) -> None:
    """Fail early on files that will not load at runtime. Checks only what is cheap and certain."""
    ext = path.suffix.lower()
    if ext == ".onnx":
        try:
            import onnx
        except ImportError:
            return
        try:
            onnx.checker.check_model(str(path))
        except Exception as e:
            raise BundleError(f"{path.name} is not a valid ONNX model: {e}") from e
    elif ext in (".npy", ".npz"):
        import numpy as np

        try:
            np.load(path, allow_pickle=False)
        except Exception as e:
            raise BundleError(f"{path.name} is not a plain NumPy array file: {e}") from e
    elif ext in (".joblib", ".pkl"):
        try:
            import joblib
        except ImportError:
            return
        try:
            obj = joblib.load(path)
        except Exception as e:
            raise BundleError(f"{path.name} could not be loaded with joblib: {e}") from e
        if not (hasattr(obj, "predict") or hasattr(obj, "predict_proba") or hasattr(obj, "decision_function") or isinstance(obj, dict)):
            raise BundleError(f"{path.name} loaded as {type(obj).__name__}, which has no predict, predict_proba or decision_function")
    elif ext not in _AUX_EXTS and ext not in _EXT_FRAMEWORK:
        raise BundleError(f"{path.name}: unsupported file type '{ext}'. Accepted: .onnx, .joblib, .pkl, .npy, .npz, .pt, plus tokenizer or config files")


def _load_builder(dotted: str):
    if ":" not in dotted:
        raise BundleError(f"convert.builder must look like package.module:function, got '{dotted}'")
    mod, fn = dotted.split(":", 1)
    return getattr(importlib.import_module(mod), fn)


def convert_to_onnx(src: Path, dst: Path, input_shape: list[int], kind: str, builder: Optional[str] = None, input_name: str = "input", output_name: str = "output") -> Path:
    """Convert TorchScript, or a state dict with a builder, to ONNX with a dynamic batch axis."""
    try:
        import torch
    except ImportError as e:
        raise BundleError("converting to ONNX needs torch; export ONNX in the notebook instead, or install torch here") from e
    from parallax.pipelines.training.reid.export import export_onnx

    if kind == "torchscript":
        model = torch.jit.load(str(src), map_location="cpu")
    elif kind == "state_dict":
        if not builder:
            raise BundleError(
                "a state dict has no architecture. Set convert.builder to a function that builds the model, "
                "or export ONNX from the notebook where the model class is defined."
            )
        model = _load_builder(builder)()
        sd = torch.load(str(src), map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd)
    else:
        raise BundleError(f"convert.from must be torchscript or state_dict, got '{kind}'")
    if len(input_shape) == 2:
        # An image size [H, W]: the batch and channel axes are implied.
        input_shape = [3, *input_shape]
    shape = list(input_shape)
    # Image models go through the shared exporter, which takes [H, W]; other inputs export directly.
    if len(shape) == 3 and shape[0] == 3:
        return export_onnx(model, dst, shape[1:], input_name=input_name, output_name=output_name)
    import warnings

    model.eval()
    dummy = torch.randn(2, *shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kwargs = dict(input_names=[input_name], output_names=[output_name], dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}}, opset_version=17)
        try:
            torch.onnx.export(model, dummy, str(dst), dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(model, dummy, str(dst), **kwargs)
    return dst


def load_spec(spec_path: str | Path) -> dict[str, Any]:
    p = Path(spec_path)
    if not p.exists():
        raise FileNotFoundError(f"wrap spec not found: {p}")
    spec = yaml.safe_load(p.read_text()) or {}
    for k in ("module", "component", "name", "files"):
        if k not in spec:
            raise BundleError(f"wrap spec {p} is missing '{k}'")
    return spec


def wrap(spec_path: str | Path, out_dir: str | Path, make_zip: bool = True) -> tuple[Path, list[str]]:
    """Build a bundle from a spec. Returns (bundle zip or folder, contract warnings)."""
    spec_path = Path(spec_path)
    spec = load_spec(spec_path)
    base = spec_path.parent
    module, component = spec["module"], spec["component"]
    if module not in KNOWN_COMPONENTS or component not in KNOWN_COMPONENTS[module]:
        raise BundleError(f"unknown {module}/{component}; accepted pairs are listed in KNOWN_COMPONENTS in parallax/core/bundle.py")
    files: dict[str, Path] = {}
    for dest, src in spec["files"].items():
        sp = Path(src)
        sp = sp if sp.is_absolute() else base / sp
        if not sp.exists():
            raise BundleError(f"file '{src}' listed under files does not exist (looked at {sp})")
        files[dest] = sp

    io = dict(spec.get("io") or {})
    preprocess = dict(spec.get("preprocess") or {})
    conv = spec.get("convert")
    tmp = None
    if conv:
        accepted = KNOWN_COMPONENTS[module][component]["framework"]
        if "onnx" not in accepted:
            raise BundleError(f"{module}/{component} does not accept ONNX, so convert makes no sense here")
        src_name = conv.get("file") or next(iter(files))
        if src_name not in files:
            raise BundleError(f"convert.file '{src_name}' is not one of the files listed")
        shape = conv.get("input_shape") or preprocess.get("input_size")
        if not shape:
            raise BundleError("convert needs convert.input_shape (without the batch axis) or preprocess.input_size")
        tmp = tempfile.TemporaryDirectory()
        onnx_name = conv.get("as", "model.onnx")
        converted = convert_to_onnx(
            files.pop(src_name), Path(tmp.name) / onnx_name, list(shape), conv.get("from", "torchscript"), conv.get("builder"),
            io.get("input", "input"), io.get("output", "output"),
        )
        files[onnx_name] = converted
        framework = "onnx"
    else:
        model_files = {k: v for k, v in files.items() if v.suffix.lower() in _EXT_FRAMEWORK}
        framework = spec.get("framework") or infer_framework(model_files or files)
    try:
        for p in files.values():
            check_file(p, framework)
        warns = contract_warnings(module, component, io, preprocess, spec.get("calibration") or {})
        training = dict(spec.get("training") or {})
        training.setdefault("wrapped_from", str(spec_path))
        out = export_bundle(
            out_dir=out_dir,
            module=module,
            component=component,
            name=spec["name"],
            version=spec.get("version"),
            files=files,
            framework=framework,
            io=io,
            preprocess=preprocess,
            metrics=spec.get("metrics") or {},
            calibration=spec.get("calibration") or {},
            training=training,
            licence=spec.get("licence") or {},
            intended_use=spec.get("intended_use", ""),
            limitations=spec.get("limitations", ""),
            make_zip=make_zip,
        )
    finally:
        if tmp is not None:
            tmp.cleanup()
    return out, warns
