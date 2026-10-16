"""Turn Sana's exported v2 fall classifier into a Parallax ``anomaly/fall`` bundle.

The source is ``parallax_m1_bundle.zip``, which her notebook wrote in its own manifest format
(Part H). Only ``fall_clf.joblib`` is used: the Coffee-room HistGradientBoostingClassifier on
``pose-window-v3`` features, with threshold 0.586 from her ``head_config.json``. The UCF temporal
head in the same zip needs SigLIP 2 features that Parallax does not compute yet, so it is left out.

The pickle was written by scikit-learn 1.6.1 and does not unpickle under the platform's newer
scikit-learn as it is, because 1.6.1 recorded the module of its Cython loss as a top-level
``_loss``. The script therefore:

1. builds a fixed set of probe feature vectors from synthetic upright, lying and falling windows,
2. scores them with the original pickle under scikit-learn 1.6.1 (``sklearn_reference.py``, run
   in a separate virtual environment so the platform's environment is never changed),
3. loads the pickle here with the module alias, checks that every probe gets the same probability,
4. saves the model again with the platform's scikit-learn and writes the bundle described by
   ``configs/module1/fall_v2_spec.yaml``, adding the parity result to its provenance.

The spec has the format of ``parallax bundle wrap``, but the bundle is written with
``export_bundle`` directly, because ``wrap`` does not accept the ``features.py`` recipe file.

Usage, from the repository root::

    python scripts/module1/wrap_v2_fall.py probes                  # writes the probe features
    <python with scikit-learn 1.6.1> scripts/module1/sklearn_reference.py \\
        runs/module1/v2_fall/fall_clf.joblib runs/module1/v2_fall/probes.npz runs/module1/v2_fall/reference.npz
    python scripts/module1/wrap_v2_fall.py wrap                    # checks parity, writes the bundle
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
SOURCE_ZIP = REPO.parent / "parallax_m1_bundle.zip"
WORK = REPO / "runs" / "module1" / "v2_fall"
SPEC = REPO / "configs" / "module1" / "fall_v2_spec.yaml"
OUT = REPO / "runs" / "module1" / "bundles" / "anomaly_fall_v2"
TOLERANCE = 1e-9


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _synthetic_window(rng: np.random.Generator, T: int, kind: str, H: int) -> tuple[list, list]:
    """One person's keypoints and boxes over T frames: upright, lying, or falling midway."""
    kps, boxes = [], []
    cx, floor = rng.uniform(0.3, 0.7) * H * 4 / 3, rng.uniform(0.75, 0.95) * H
    height = rng.uniform(0.35, 0.7) * H
    t_fall = rng.integers(1, max(2, T - 1))
    for t in range(T):
        a = 0.0
        if kind == "lying":
            a = rng.uniform(1.2, 1.6)
        elif kind == "falling":
            a = min(1.0, max(0.0, (t - t_fall) / 3)) * rng.uniform(1.2, 1.6)
        elif kind == "bending":
            a = rng.uniform(0.3, 0.9)
        k = np.zeros((17, 3), np.float32)
        k[:, 2] = rng.uniform(0.2, 1.0, 17)
        # Joints along a body axis rotated by angle a from vertical, pivoting at the feet.
        frac = np.array([0.93, 0.95, 0.95, 0.94, 0.94, 0.82, 0.82, 0.68, 0.68, 0.55, 0.55, 0.52, 0.52, 0.28, 0.28, 0.02, 0.02])
        side = np.array([0, -1, 1, -1, 1, -1, 1, -1.3, 1.3, -1.4, 1.4, -0.6, 0.6, -0.5, 0.5, -0.5, 0.5]) * 0.1 * height
        r = frac * height
        k[:, 0] = cx + r * np.sin(a) + side * np.cos(a)
        k[:, 1] = floor - r * np.cos(a) + side * np.sin(a)
        k[:, :2] += rng.normal(0, 0.01 * height, (17, 2))
        if rng.random() < 0.08:
            k[:] = np.nan
        missing = bool(np.isnan(k).all())
        kps.append(None if missing and rng.random() < 0.5 else k)
        if missing:
            boxes.append([np.nan] * 4)
        else:
            boxes.append([float(np.min(k[:, 0]) - 5), float(np.min(k[:, 1]) - 5), float(np.max(k[:, 0]) + 5), float(np.max(k[:, 1]) + 5)])
    return kps, boxes


def make_probes(n: int = 600, seed: int = 0) -> np.ndarray:
    from parallax.modules.anomaly.recipes import pose_window_v3

    rng = np.random.default_rng(seed)
    X = []
    for i in range(n):
        kind = ["upright", "lying", "falling", "bending"][i % 4]
        T = int(rng.integers(4, 26))
        H = int(rng.choice([240, 480, 720]))
        kps, boxes = _synthetic_window(rng, T, kind, H)
        fps = float(rng.choice([5.0, 10.0, 12.5]))
        X.append(pose_window_v3.extract(kps, boxes, fps, frame_h=H))
    X = np.stack(X)
    # Perturbed copies widen the coverage of the feature space beyond the synthetic poses.
    noisy = X[: n // 2] + rng.normal(0, 0.2, X[: n // 2].shape).astype(np.float32)
    return np.concatenate([X, noisy]).astype(np.float32)


def extract_source() -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SOURCE_ZIP) as zf:
        for name in ("fall_clf.joblib", "head_config.json", "manifest.json", "module1_results.json"):
            (WORK / name).write_bytes(zf.read(name))
    return WORK / "fall_clf.joblib"


def cmd_probes() -> None:
    src = extract_source()
    np.savez(WORK / "probes.npz", X=make_probes())
    print(f"source model: {src} (sha256 {_sha256(src)})")
    print(f"probes: {WORK / 'probes.npz'}; now run sklearn_reference.py with scikit-learn 1.6.1")


def cmd_wrap() -> None:
    import joblib
    import sklearn

    from parallax.core.bundle import validate_bundle
    from parallax.modules.anomaly.module import load_sklearn_model

    src = WORK / "fall_clf.joblib"
    head = json.loads((WORK / "head_config.json").read_text())
    ref = np.load(WORK / "reference.npz")
    X = np.load(WORK / "probes.npz")["X"]
    model = load_sklearn_model(src)
    p = model.predict_proba(X)[:, 1]
    diff = float(np.max(np.abs(p - ref["p"])))
    print(f"parity on {len(X)} probes: max |p_new - p_ref| = {diff:.3g} (reference scikit-learn {ref['sklearn_version']})")
    if diff > TOLERANCE:
        raise SystemExit("the converted model does not reproduce the original probabilities; not wrapping")
    converted = WORK / "model.joblib"
    joblib.dump(model, converted)

    spec = yaml.safe_load(SPEC.read_text())
    assert abs(spec["calibration"]["threshold"] - head["fall_threshold"]) < 1e-12, "spec threshold differs from head_config.json"
    spec["training"]["conversion"] = {
        "source_zip_sha256": _sha256(SOURCE_ZIP),
        "source_model_sha256": _sha256(src),
        "trained_with_sklearn": head.get("sklearn_version"),
        "converted_with_sklearn": sklearn.__version__,
        "parity_probes": int(len(X)),
        "parity_max_abs_diff": diff,
        "probability_range_on_probes": [float(p.min()), float(p.max())],
    }
    zip_path = export_from_spec(spec, OUT)
    errors = validate_bundle(OUT)
    print(f"bundle: {zip_path}; validate: {'ok' if not errors else errors}")


def export_from_spec(spec: dict, out_dir: Path) -> Path:
    """The same steps as ``parallax bundle wrap``, except that a ``.py`` feature recipe is accepted.

    ``wrap`` refuses files ending in ``.py``, but an anomaly bundle must carry its feature recipe as
    ``features.py``, so the spec is passed to ``export_bundle`` here after the same checks.
    """
    from parallax.core.bundle import export_bundle
    from parallax.pipelines.training.wrap import check_file, contract_warnings

    files = {dest: (SPEC.parent / rel).resolve() for dest, rel in spec["files"].items()}
    for p in files.values():
        if p.suffix != ".py":
            check_file(p, spec["framework"])
    for w in contract_warnings(spec["module"], spec["component"], spec.get("io") or {}, {}, spec.get("calibration") or {}):
        print("warning:", w)
    return export_bundle(
        out_dir=out_dir,
        module=spec["module"],
        component=spec["component"],
        name=spec["name"],
        version=spec.get("version"),
        files=files,
        framework=spec["framework"],
        io=spec.get("io") or {},
        metrics=spec.get("metrics") or {},
        calibration=spec.get("calibration") or {},
        training=spec.get("training") or {},
        licence=spec.get("licence") or {},
        intended_use=spec.get("intended_use", ""),
        limitations=spec.get("limitations", ""),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["probes", "wrap"])
    {"probes": cmd_probes, "wrap": cmd_wrap}[ap.parse_args().step]()
