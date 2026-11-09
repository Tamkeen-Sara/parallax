"""The licence register and scripts/check_licences.py."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from parallax.core.licences import check_components, load_register

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "docs" / "LICENCES.md"
SCRIPT = ROOT / "scripts" / "check_licences.py"


def test_repository_configs_are_all_registered():
    assert check_components(ROOT, REGISTER) == {}


def test_register_seeds_the_plan_components():
    entries = load_register(REGISTER)
    for i in ("rfdetr", "rtmpose", "bytetrack", "siglip2", "skeletongait", "qwen3", "qwen3-vl-2b", "grounded-sam-2",
              "cvat", "label-studio", "x-anylabeling", "iust_personreid", "pets2006", "nwpu_campus", "rwf2000"):
        assert i in entries, i
    assert entries["skeletongait"].tag == "research" and entries["x-anylabeling"].tag == "research"
    assert entries["rfdetr"].tag == "product"


def make_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    shutil.copy(REGISTER, root / "docs" / "LICENCES.md")
    (root / "configs" / "sites").mkdir(parents=True)
    (root / "configs" / "training").mkdir(parents=True)
    (root / "configs" / "sites" / "s.yaml").write_text(yaml.safe_dump({
        "perception": {"detector": "rfdetr", "pose": "rtmpose", "tracker": "bytetrack"},
        "agent": {"provider": "openai_compatible", "model": "qwen3:8b"}}))
    return root


def run(root: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root), *extra], capture_output=True, text=True)


def test_script_fails_on_a_component_missing_from_the_register(tmp_path):
    root = make_root(tmp_path)
    assert run(root, "--bundles").returncode == 0
    (root / "configs" / "training" / "t.yaml").write_text(yaml.safe_dump(
        {"backbone": "mystery-vit", "datasets": [{"name": "market1501"}, {"name": "secret_faces"}]}))
    res = run(root, "--bundles")
    assert res.returncode == 1
    assert "mystery-vit" in res.stdout and "secret_faces" in res.stdout and "market1501:" not in res.stdout


def test_script_reads_bundle_manifests(tmp_path):
    root = make_root(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"name": "x", "training": {"datasets": ["le2i", "ur-fall"]},
                                    "licence": {"components": ["ultralytics", "dino-x-cloud"]}}))
    res = run(root, "--bundles", str(manifest))
    assert res.returncode == 1 and "dino-x-cloud" in res.stdout and "le2i:" not in res.stdout


def test_a_hosted_model_is_only_collected_when_its_provider_is_used(tmp_path):
    root = make_root(tmp_path)
    (root / "configs" / "sites" / "s.yaml").write_text(yaml.safe_dump(
        {"agent": {"provider": "scripted", "model": "unregistered-model"}}))
    assert check_components(root) == {}


@pytest.mark.parametrize("row,match", [
    ("| `x` | X | 1 | MIT | free | anywhere | unverified |", "tag"),
    ("| `x` | X | 1 | MIT | product | anywhere | yesterday |", "checked"),
    ("| `rfdetr` | X | 1 | MIT | product | anywhere | unverified |", "twice"),
    ("| `x` | X | MIT | product | unverified |", "7 columns"),
])
def test_malformed_register_rows_are_rejected(tmp_path, row, match):
    reg = tmp_path / "LICENCES.md"
    reg.write_text(REGISTER.read_text(encoding="utf-8") + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_register(reg)
