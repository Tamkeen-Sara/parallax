"""The model bundle contract and the artifact registry.

A bundle is the only thing that crosses from training (a Kaggle notebook or the lab
workstation) into the platform. It is a folder or zip file with a fixed shape::

    <bundle>/
      manifest.json       what this is, how to feed it, where it came from
      model.onnx          (or other weight files listed in manifest["files"])
      eval.json           metrics computed where it was trained (optional but expected)
      calibration.json    operating thresholds chosen on validation data (optional)

This file is deliberately standard-library only, so a Kaggle notebook can import it with
nothing but ``pip install`` of this repository, or even by copying this single file.

Typical use at the end of a notebook::

    from parallax.core.bundle import export_bundle
    export_bundle(
        out_dir="/kaggle/working/bundle",
        module="reid", component="appearance", name="clip-reid-vitb16",
        files={"model.onnx": "/kaggle/working/reid.onnx"},
        framework="onnx",
        io={"input": "images", "output": "embeddings", "embedding_dim": 512},
        preprocess={"input_size": [256, 128], "mean": [0.481, 0.458, 0.408],
                    "std": [0.269, 0.261, 0.276], "color": "RGB"},
        metrics={"market1501": {"rank1": 0.89, "mAP": 0.79}},
        calibration={"tau_accept": 0.72, "tau_reject": 0.55, "margin_ambiguous": 0.04},
        training={"datasets": [{"name": "market1501"}], "notebook": "parallax-reid-train"},
    )
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Optional

SCHEMA_VERSION = "1.0"

# Which components each module may ship, and what the platform expects from each.
KNOWN_COMPONENTS: dict[str, dict[str, dict[str, Any]]] = {
    "reid": {
        "appearance": {"framework": {"onnx"}, "requires_io": ["embedding_dim"]},
        "gait": {"framework": {"onnx", "numpy"}, "requires_io": ["embedding_dim"]},
    },
    "anomaly": {
        "fall": {"framework": {"onnx", "sklearn", "numpy", "torchscript"}, "requires_io": []},
        "aggression": {"framework": {"onnx", "sklearn", "numpy", "torchscript"}, "requires_io": []},
        "unusual_motion": {"framework": {"onnx", "sklearn", "numpy"}, "requires_io": []},
        "known_harm": {"framework": {"onnx", "torchscript"}, "requires_io": []},
    },
    "search": {
        "text_image": {"framework": {"onnx"}, "requires_io": ["embedding_dim"]},
        "attributes": {"framework": {"onnx"}, "requires_io": ["attributes", "search_attributes"]},
    },
    "perception": {
        "detector": {"framework": {"onnx", "rfdetr"}, "requires_io": []},
        "pose": {"framework": {"onnx"}, "requires_io": []},
    },
}

REQUIRED_MANIFEST_KEYS = ["schema_version", "module", "component", "name", "version", "framework", "files", "created_at"]
# Every bundle carries a licence tag in manifest["licence"]["tag"]: "product" when every part of it
# (code, weights and training data) allows commercial use, "research" otherwise. The product
# build loads product bundles only. See docs/LICENCES.md.
LICENCE_TAGS = ("product", "research")


class BundleError(ValueError):
    pass


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _default_version() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y.%m.%d-%H%M%S")


def export_bundle(
    out_dir: str | Path,
    module: str,
    component: str,
    name: str,
    files: dict[str, str | Path],
    framework: str = "onnx",
    version: Optional[str] = None,
    io: Optional[dict[str, Any]] = None,
    preprocess: Optional[dict[str, Any]] = None,
    metrics: Optional[dict[str, Any]] = None,
    calibration: Optional[dict[str, Any]] = None,
    training: Optional[dict[str, Any]] = None,
    licence: Optional[dict[str, str]] = None,
    licence_tag: str = "research",
    intended_use: str = "",
    limitations: str = "",
    make_zip: bool = True,
) -> Path:
    """Write a bundle folder (and a zip next to it). Returns the zip path, or the folder if make_zip is False.

    ``licence_tag`` defaults to ``research``, the cautious choice: a bundle trained on research-only
    data or code must never reach the product build by accident. Pass ``product`` only when every
    part of the bundle allows commercial use.
    """
    if licence_tag not in LICENCE_TAGS:
        raise BundleError(f"licence_tag must be one of {LICENCE_TAGS}")
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    hashes: dict[str, str] = {}
    for dest_name, src in files.items():
        src = Path(src)
        if not src.exists():
            raise BundleError(f"file listed in bundle does not exist: {src}")
        dst = out / dest_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        hashes[dest_name] = sha256_file(dst)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "module": module,
        "component": component,
        "name": name,
        "version": version or _default_version(),
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "framework": framework,
        "files": hashes,
        "io": io or {},
        "preprocess": preprocess or {},
        "training": training or {},
        "licence": {**(licence or {}), "tag": licence_tag},
        "intended_use": intended_use,
        "limitations": limitations,
    }
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        manifest["training"].setdefault("platform", "kaggle")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "eval.json").write_text(json.dumps(metrics or {}, indent=2))
    (out / "calibration.json").write_text(json.dumps(calibration or {}, indent=2))
    errors = validate_bundle(out)
    if errors:
        raise BundleError("exported bundle is invalid: " + "; ".join(errors))
    if not make_zip:
        return out
    zip_path = out.parent / (out.name + ".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out))
    return zip_path


def load_manifest(bundle_dir: str | Path) -> dict[str, Any]:
    p = Path(bundle_dir) / "manifest.json"
    if not p.exists():
        raise BundleError(f"no manifest.json in {bundle_dir}")
    return json.loads(p.read_text())


def validate_bundle(bundle_dir: str | Path) -> list[str]:
    """Return a list of problems. An empty list means the bundle honours the contract."""
    errors: list[str] = []
    bundle_dir = Path(bundle_dir)
    try:
        m = load_manifest(bundle_dir)
    except BundleError as e:
        return [str(e)]
    except json.JSONDecodeError as e:
        return [f"manifest.json is not valid JSON: {e}"]
    for k in REQUIRED_MANIFEST_KEYS:
        if k not in m:
            errors.append(f"manifest is missing '{k}'")
    if errors:
        return errors
    if m["schema_version"].split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        errors.append(f"schema_version {m['schema_version']} is incompatible with {SCHEMA_VERSION}")
    comps = KNOWN_COMPONENTS.get(m["module"])
    if comps is None:
        errors.append(f"unknown module '{m['module']}', expected one of {sorted(KNOWN_COMPONENTS)}")
    elif m["component"] not in comps:
        errors.append(f"unknown component '{m['component']}' for module '{m['module']}', expected one of {sorted(comps)}")
    else:
        spec = comps[m["component"]]
        if m["framework"] not in spec["framework"]:
            errors.append(f"framework '{m['framework']}' not accepted for {m['module']}/{m['component']}, expected {sorted(spec['framework'])}")
        for key in spec["requires_io"]:
            if key not in m.get("io", {}):
                errors.append(f"io.{key} is required for {m['module']}/{m['component']}")
    tag = (m.get("licence") or {}).get("tag") if isinstance(m.get("licence"), dict) else None
    if tag not in LICENCE_TAGS:
        errors.append(f"manifest licence.tag must be one of {LICENCE_TAGS}; re-export the bundle with "
                      "export_bundle(licence_tag=...) or add the tag to manifest.json")
    if not m["files"]:
        errors.append("manifest lists no files")
    for name, digest in m["files"].items():
        fp = bundle_dir / name
        if not fp.exists():
            errors.append(f"listed file missing: {name}")
        elif sha256_file(fp) != digest:
            errors.append(f"hash mismatch for {name}: the file changed after export")
    for opt in ("eval.json", "calibration.json"):
        fp = bundle_dir / opt
        if fp.exists():
            try:
                json.loads(fp.read_text())
            except json.JSONDecodeError:
                errors.append(f"{opt} is not valid JSON")
    return errors


class Registry:
    """Pinned artifacts. A module loads whatever version is marked production for its key."""

    def __init__(self, root: str | Path = "artifacts"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "registry.json"
        if not self.index_path.exists():
            self._write({"schema_version": SCHEMA_VERSION, "entries": {}})

    def _read(self) -> dict[str, Any]:
        return json.loads(self.index_path.read_text())

    def _write(self, data: dict[str, Any]) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.index_path)

    @staticmethod
    def key(module: str, component: str) -> str:
        return f"{module}/{component}"

    def import_bundle(self, source: str | Path, note: str = "") -> dict[str, Any]:
        """Copy a bundle (zip or folder) into the registry as a staged version after validation."""
        source = Path(source)
        import tempfile

        staging = Path(tempfile.mkdtemp(prefix="_incoming_", dir=self.root))
        if source.is_file() and source.suffix == ".zip":
            with zipfile.ZipFile(source) as zf:
                zf.extractall(staging)
            # Some exporters zip the parent folder; descend to the folder holding manifest.json.
            found = list(staging.rglob("manifest.json"))
            if not found:
                raise BundleError("zip contains no manifest.json")
            bundle_dir = found[0].parent
        elif source.is_dir():
            bundle_dir = source
        else:
            raise BundleError(f"bundle source must be a .zip or a folder: {source}")
        errors = validate_bundle(bundle_dir)
        if errors:
            raise BundleError("bundle rejected: " + "; ".join(errors))
        m = load_manifest(bundle_dir)
        dest = self.root / m["module"] / m["component"] / m["version"]
        if dest.exists():
            existing = load_manifest(dest)
            if existing.get("files") != m["files"]:
                shutil.rmtree(staging, ignore_errors=True)
                raise BundleError(
                    f"version {m['version']} of {m['module']}/{m['component']} is already registered with different files; "
                    "export the new weights under a new version"
                )
            shutil.rmtree(dest)
        shutil.copytree(bundle_dir, dest)
        if staging.exists():
            shutil.rmtree(staging)
        data = self._read()
        k = self.key(m["module"], m["component"])
        entry = data["entries"].setdefault(k, {"production": None, "versions": {}})
        entry["versions"][m["version"]] = {
            "name": m["name"],
            "path": str(dest.relative_to(self.root)),
            "status": "staged",
            "imported_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "framework": m["framework"],
            "metrics": _read_json(dest / "eval.json"),
            "licence_tag": m["licence"]["tag"],
            "note": note,
            "gate": None,
        }
        self._write(data)
        return {"key": k, "version": m["version"], "path": str(dest)}

    def set_status(self, module: str, component: str, version: str, status: str, gate: Optional[dict[str, Any]] = None) -> None:
        data = self._read()
        k = self.key(module, component)
        entry = data["entries"][k]
        if version not in entry["versions"]:
            raise BundleError(f"{k} has no version {version}")
        if status == "production":
            prev = entry.get("production")
            if prev and prev != version and prev in entry["versions"]:
                entry["versions"][prev]["status"] = "archived"
            entry["production"] = version
        entry["versions"][version]["status"] = status
        if gate is not None:
            entry["versions"][version]["gate"] = gate
        self._write(data)

    def promote(self, module: str, component: str, version: str, gate: Optional[dict[str, Any]] = None) -> None:
        self.set_status(module, component, version, "production", gate)

    def reject(self, module: str, component: str, version: str, gate: Optional[dict[str, Any]] = None) -> None:
        entry = self._read()["entries"].get(self.key(module, component), {})
        if entry.get("production") == version:
            raise BundleError("refusing to reject the version currently in production; promote a replacement first")
        self.set_status(module, component, version, "rejected", gate)

    def resolve(self, module: str, component: str, selector: str = "production") -> Optional[Path]:
        """Return the bundle directory for a selector: production, latest, or an explicit version."""
        data = self._read()
        entry = data["entries"].get(self.key(module, component))
        if not entry:
            return None
        if selector == "production":
            ver = entry.get("production")
        elif selector == "latest":
            ok = [v for v, e in entry["versions"].items() if e["status"] != "rejected"]
            ver = sorted(ok)[-1] if ok else None
        else:
            ver = selector if selector in entry["versions"] else None
        if not ver:
            return None
        return self.root / entry["versions"][ver]["path"]

    def list(self) -> dict[str, Any]:
        return self._read()["entries"]

    def licence_tag(self, module: str, component: str, version: str) -> Optional[str]:
        """The version's licence tag, or None for a version imported before tags existed."""
        e = self._read()["entries"].get(self.key(module, component), {}).get("versions", {}).get(version)
        if not e:
            raise BundleError(f"{self.key(module, component)} has no version {version}")
        if e.get("licence_tag"):
            return e["licence_tag"]
        m = load_manifest(self.root / e["path"])
        return (m.get("licence") or {}).get("tag") if isinstance(m.get("licence"), dict) else None

    def set_licence_tag(self, module: str, component: str, version: str, tag: str) -> None:
        """Tag a version imported before tags existed, in the registry and in its manifest copy."""
        if tag not in LICENCE_TAGS:
            raise BundleError(f"tag must be one of {LICENCE_TAGS}")
        data = self._read()
        e = data["entries"].get(self.key(module, component), {}).get("versions", {}).get(version)
        if not e:
            raise BundleError(f"{self.key(module, component)} has no version {version}")
        e["licence_tag"] = tag
        self._write(data)
        mp = self.root / e["path"] / "manifest.json"
        m = json.loads(mp.read_text())
        m["licence"] = {**(m.get("licence") if isinstance(m.get("licence"), dict) else {}), "tag": tag}
        mp.write_text(json.dumps(m, indent=2))

    def version_of(self, module: str, component: str, selector: str = "production") -> Optional[str]:
        p = self.resolve(module, component, selector)
        return p.name if p is not None else None


def _read_json(p: Path) -> dict[str, Any]:
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}
