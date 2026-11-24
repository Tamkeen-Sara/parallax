"""The setup and sharing scripts: the share pack round trip, its safety checks, and the environment check."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from parallax.core.bundle import Registry, export_bundle

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


share_pack = load("share_pack")
check_env = load("check_env")


def make_repo(root: Path) -> Path:
    """A small fake repository with one campus site file, one timetable CSV, a footage clip and one production bundle."""
    (root / "configs" / "sites").mkdir(parents=True)
    (root / "configs" / "timetable").mkdir(parents=True)
    (root / "data" / "Footage").mkdir(parents=True)
    (root / "configs" / "sites" / "campus_real.yaml").write_text("site: campus_real\n")
    (root / "configs" / "timetable" / "seecs_fall2026.csv").write_text("room,weekday\nCR1,Mon\n")
    (root / "data" / "Footage" / "clip.mp4").write_bytes(b"not a real video" * 100)
    w = root / "w.npy"
    np.save(w, np.zeros(4, np.float32))
    folder = export_bundle(root / "built", "reid", "gait", "skeletongait-test", {"model.npy": w}, framework="numpy", version="v1",
                           io={"embedding_dim": 4}, licence={"code": "academic"}, licence_tag="research", make_zip=False)
    reg = Registry(root / "artifacts")
    res = reg.import_bundle(folder)
    reg.promote("reid", "gait", res["version"])
    return root


def test_pack_then_unpack_recreates_the_private_files_and_the_bundle(tmp_path):
    sender, receiver, out = tmp_path / "sender", tmp_path / "receiver", tmp_path / "share"
    make_repo(sender)
    manifest = share_pack.pack(sender, out, with_footage=True)
    assert {f["name"] for f in manifest["files"]} == {"private_files.zip", "bundles.zip", "campus_footage.zip"}
    assert manifest["bundles"] == [{"key": "reid/gait", "version": "v1"}]
    receiver.mkdir()
    report = share_pack.unpack(receiver, out)
    assert sorted(report["private"]) == ["configs/sites/campus_real.yaml", "configs/timetable/seecs_fall2026.csv"]
    assert report["footage"] == ["data/Footage/clip.mp4"]
    assert report["bundles"] == ["reid/gait v1"]
    assert (receiver / "configs" / "sites" / "campus_real.yaml").read_text() == "site: campus_real\n"
    assert Registry(receiver / "artifacts").resolve("reid", "gait", "production") is not None, "the bundle is installed and promoted"


def test_footage_is_only_packed_when_asked(tmp_path):
    make_repo(tmp_path / "s")
    manifest = share_pack.pack(tmp_path / "s", tmp_path / "out")
    assert "campus_footage.zip" not in {f["name"] for f in manifest["files"]}


def test_a_changed_file_is_refused_before_anything_is_written(tmp_path):
    sender, receiver, out = tmp_path / "s", tmp_path / "r", tmp_path / "out"
    make_repo(sender)
    share_pack.pack(sender, out)
    with open(out / "private_files.zip", "ab") as f:
        f.write(b"tampered")
    receiver.mkdir()
    with pytest.raises(share_pack.PackError, match="hash mismatch"):
        share_pack.unpack(receiver, out)
    assert not (receiver / "configs").exists()


def test_a_zip_that_tries_to_write_outside_the_allowlist_is_refused_whole(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("configs/sites/campus_real.yaml", "fine")
        zf.writestr("../escape.txt", "no")
    root = tmp_path / "repo"
    root.mkdir()
    with pytest.raises(share_pack.PackError, match="unsafe path"):
        share_pack.extract_allowed(bad, root, share_pack.PRIVATE_PATTERNS)
    assert not (root / "configs").exists(), "every name is checked before any file is written"
    other = tmp_path / "other.zip"
    with zipfile.ZipFile(other, "w") as zf:
        zf.writestr("parallax/core/config.py", "import os")
    with pytest.raises(share_pack.PackError, match="allowlist"):
        share_pack.extract_allowed(other, root, share_pack.PRIVATE_PATTERNS)


def test_packing_nothing_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(share_pack.PackError, match="nothing to pack"):
        share_pack.pack(tmp_path / "empty", tmp_path / "out")


def test_the_environment_check_reads_key_names_but_never_values(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# a comment\nHF_TOKEN=hf_secretvalue\nGROQ_API_KEYS=\nANTHROPIC_API_KEY=   \n")
    filled = check_env.env_keys_filled(env)
    assert filled == {"HF_TOKEN": True, "GROQ_API_KEYS": False, "ANTHROPIC_API_KEY": False}
    text = " ".join(f"{c.name} {c.detail} {c.unlocks}" for c in check_env.gather(tmp_path))
    assert "hf_secretvalue" not in text


def test_the_environment_check_lists_production_bundles(tmp_path):
    make_repo(tmp_path)
    assert check_env.production_bundles(tmp_path) == ["reid/gait"]
    checks = {c.name: c for c in check_env.gather(tmp_path)}
    assert checks["Trained model bundles (artifacts/)"].detail == "1 of 4 in production"
    assert not checks["Trained model bundles (artifacts/)"].ok
    summary = "\n".join(check_env.summarise(list(checks.values())))
    assert "no   Use the real trained models" in summary


def test_the_model_download_table_matches_the_compose_file():
    fetch = load("fetch_models")
    compose = (SCRIPTS.parent / "docker-compose.models.yml").read_text()
    for _repo, _file, dest in [m for group in fetch.MODELS.values() for m in group]:
        assert Path(dest).name in compose, f"{dest} is not used by docker-compose.models.yml"
