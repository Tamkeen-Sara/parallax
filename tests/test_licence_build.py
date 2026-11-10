"""Licence tags on bundles and the product build (plan Task 2.6)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from parallax.core.bundle import BundleError, export_bundle
from parallax.core.config import Settings, StoreConfig
from parallax.core.context import Context


def gait_bundle(tmp: Path, tag: str = "research", version: str = "v1") -> Path:
    w = tmp / "w.npy"
    np.save(w, np.zeros(4, np.float32))
    return export_bundle(tmp / f"gait_{tag}_{version}", "reid", "gait", "skeletongait-test", {"model.npy": w}, framework="numpy",
                         version=version, io={"embedding_dim": 4}, licence={"code": "OpenGait, academic use"}, licence_tag=tag)


def ctx_for(tmp: Path, build: str) -> Context:
    s = Settings(build=build, store=StoreConfig(url=f"sqlite:///{tmp}/db.sqlite", evidence_dir=str(tmp / "ev"),
                                                eventlog_path=str(tmp / "log.jsonl"), artifacts_dir=str(tmp / "artifacts")))
    return Context.from_settings(s)


def test_product_build_refuses_a_research_bundle_and_research_build_loads_it(tmp_path):
    research = ctx_for(tmp_path, "research")
    research.registry.import_bundle(gait_bundle(tmp_path))
    research.registry.promote("reid", "gait", "v1")
    assert research.bundle_dir("reid", "gait").name == "v1"
    product = ctx_for(tmp_path, "product")
    with pytest.raises(BundleError, match=r"product build refused bundle reid/gait version v1: its licence tag is 'research'"):
        product.bundle_dir("reid", "gait")
    assert product.log.records(kind="bundle_refused")[0]["payload"]["module"] == "reid"
    # A product-tagged bundle loads in the product build.
    product.registry.import_bundle(gait_bundle(tmp_path, "product", "v2"))
    product.registry.promote("reid", "gait", "v2")
    assert product.bundle_dir("reid", "gait").name == "v2"


def test_manifest_without_a_tag_is_rejected_at_import(tmp_path):
    folder = Path(export_bundle(tmp_path / "b", "reid", "gait", "x", {"model.npy": _npy(tmp_path)}, framework="numpy",
                                version="v1", io={"embedding_dim": 4}, make_zip=False))
    m = json.loads((folder / "manifest.json").read_text())
    m["licence"].pop("tag")
    (folder / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(BundleError, match="licence.tag"):
        ctx_for(tmp_path, "research").registry.import_bundle(folder)
    with pytest.raises(BundleError, match="licence_tag must be"):
        export_bundle(tmp_path / "c", "reid", "gait", "x", {"model.npy": _npy(tmp_path)}, framework="numpy",
                      io={"embedding_dim": 4}, licence_tag="free")


def test_old_versions_can_be_tagged_and_untagged_ones_fail_safe(tmp_path):
    ctx = ctx_for(tmp_path, "research")
    ctx.registry.import_bundle(gait_bundle(tmp_path))
    ctx.registry.promote("reid", "gait", "v1")
    data = json.loads(ctx.registry.index_path.read_text())
    data["entries"]["reid/gait"]["versions"]["v1"].pop("licence_tag")
    ctx.registry.index_path.write_text(json.dumps(data))
    mp = tmp_path / "artifacts" / "reid" / "gait" / "v1" / "manifest.json"
    m = json.loads(mp.read_text())
    m["licence"].pop("tag")
    mp.write_text(json.dumps(m))
    with pytest.raises(BundleError, match="no licence tag"):
        ctx_for(tmp_path, "product").bundle_dir("reid", "gait")
    ctx.registry.set_licence_tag("reid", "gait", "v1", "product")
    assert ctx_for(tmp_path, "product").bundle_dir("reid", "gait").name == "v1"


def _npy(tmp: Path) -> Path:
    p = tmp / "m.npy"
    np.save(p, np.zeros(4, np.float32))
    return p
