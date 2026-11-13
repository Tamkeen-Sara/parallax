"""End-to-end tests of the data pipeline on tiny synthetic videos (CPU only, no network)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from parallax.core.config import Settings, StoreConfig
from parallax.core.context import Context
from parallax.pipelines.data import DataPipelineError, run_data_pipeline
from parallax.pipelines.data.annotate import (
    GroundedSAM2Annotator,
    MotionAnnotator,
    apply_review,
    load_review,
    make_annotator,
    read_mot,
)
from parallax.pipelines.data.restore import ClaheLowLight, NoRestorer, run_restoration_bakeoff
from parallax.pipelines.data.segment import plan_clips


def make_video(path: Path, n_frames: int = 40, fps: float = 10.0, speed: int = 4, seed: int = 0, size=(160, 120)) -> Path:
    """A grey background with a textured backdrop and one white rectangle moving left to right."""
    w, h = size
    rng = np.random.default_rng(seed)
    bg = np.full((h, w, 3), 90, np.uint8)
    for _ in range(12):
        x, y = int(rng.integers(0, w - 10)), int(rng.integers(0, h - 10))
        cv2.rectangle(bg, (x, y), (x + 8, y + 8), tuple(int(c) for c in rng.integers(40, 160, 3)), -1)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        f = bg.copy()
        x = i * speed - 15  # enters from the left edge, so the first frame is clean background
        cv2.rectangle(f, (x, 40), (x + 18, 80), (250, 250, 250), -1)
        writer.write(f)
    writer.release()
    return path


def make_ctx(tmp: Path) -> Context:
    s = Settings(store=StoreConfig(url=f"sqlite:///{tmp}/db.sqlite", evidence_dir=str(tmp / "evidence"),
                                   eventlog_path=str(tmp / "eventlog.jsonl"), artifacts_dir=str(tmp / "artifacts")))
    return Context.from_settings(s)


@pytest.fixture()
def setup(tmp_path: Path):
    vids = tmp_path / "videos"
    vids.mkdir()
    make_video(vids / "a_cam1_day1.mp4", seed=1)
    make_video(vids / "a_cam2_day2.mp4", seed=2, speed=5)
    make_video(vids / "b_cam3_day1.mp4", seed=3)
    make_video(vids / "a_cam1_refused.mp4", seed=4)
    common = {"licence": "NUST internal research consent form v1", "allowed_uses": ["research"]}
    manifest = {
        "name": "synthetic",
        "description": "Tiny synthetic clips for tests.",
        "purpose": "research",
        "timezone": "+05:00",
        "holdout_sites": ["B"],
        "videos": [
            {"path": str(vids / "a_cam1_day1.mp4"), "site": "A", "camera_id": "cam1", "start_time": "2026-09-01T09:00:00+05:00", "consent": "granted", **common},
            {"path": str(vids / "a_cam2_day2.mp4"), "site": "A", "camera_id": "cam2", "start_time": "2026-09-02T09:00:00+05:00", "consent": "granted", **common},
            {"path": str(vids / "b_cam3_day1.mp4"), "site": "B", "camera_id": "cam3", "start_time": "2026-09-01T10:00:00+05:00", "consent": "granted", **common},
            {"path": str(vids / "a_cam1_refused.mp4"), "site": "A", "camera_id": "cam1", "start_time": "2026-09-01T11:00:00+05:00", "consent": "refused", **common},
            {"path": str(vids / "not_recorded_yet.mp4"), "site": "A", "camera_id": "cam9", "consent": "granted", **common},
        ],
        "segment": {"clip_seconds": 2.0, "min_clip_seconds": 0.5},
        "split": {"gold_seed_clips": 1, "audit_fraction": 0.25},
        "annotate": {"annotator": "motion", "events": {"fast_speed_px_s": 20.0, "loiter_seconds": 100}},
    }
    mpath = tmp_path / "manifest.yaml"
    mpath.write_text(yaml.safe_dump(manifest))
    return tmp_path, mpath


def test_end_to_end(setup):
    tmp, mpath = setup
    ctx = make_ctx(tmp)
    rel = run_data_pipeline(ctx, mpath, tmp / "out")
    work = Path(rel["dir"])
    assert rel["release_id"].startswith("rel-")
    assert all(v == "ran" for v in rel["stages"].values())

    # Consent: the refused video is recorded as refused, the missing one as unavailable.
    gate = json.loads((work / "stages" / "gate.json").read_text())["result"]
    by_cam = {(d.get("camera_id"), d["decision"]) for d in gate["videos"]}
    assert ("cam1", "refused") in by_cam
    assert ("cam9", "unavailable") in by_cam
    assert gate["counts"] == {"admitted": 3, "refused": 1, "unavailable": 1, "datasets_admitted": 0, "datasets_refused": 0}
    refusals = ctx.log.records(kind="data.consent_refused")
    assert len(refusals) == 1 and "consent refused" in refusals[0]["payload"]["reason"]
    assert ctx.log.records(kind="data.source_missing")

    # Splits: grouped by site, camera and day; Site B fully held out.
    split = json.loads((work / "stages" / "split.json").read_text())["result"]
    seg = json.loads((work / "stages" / "segment.json").read_text())["result"]
    assert len(seg["clips"]) == 6  # three admitted videos, four seconds each, two-second clips
    groups: dict[str, set[str]] = {}
    for c in seg["clips"]:
        groups.setdefault(f"{c['site']}|{c['camera_id']}|{c['day']}", set()).add(split["assignments"][c["clip_id"]])
        if c["site"] == "B":
            assert split["assignments"][c["clip_id"]] == "holdout_B"
        else:
            assert split["assignments"][c["clip_id"]] in {"train", "val", "test"}
    assert all(len(s) == 1 for s in groups.values())
    days = {c["day"] for c in seg["clips"] if c["camera_id"] == "cam2"}
    assert days == {"2026-09-02"}
    assert not set(split["gold_seed"]) & set(split["audit_hidden"])
    assert (work / "splits" / "audit_hidden.json").exists()

    # Annotations: MOT challenge rows and a CVAT archive per clip.
    ann = json.loads((work / "stages" / "annotate.json").read_text())["result"]
    first = sorted(ann["clips"])[0]
    rows = read_mot(work / ann["clips"][first]["mot"])
    assert rows, "the motion annotator should track the moving rectangle"
    line = (work / ann["clips"][first]["mot"]).read_text().splitlines()[0].split(",")
    assert len(line) == 10 and line[7:] == ["-1", "-1", "-1"]
    with zipfile.ZipFile(work / ann["clips"][first]["cvat"]) as zf:
        assert set(zf.namelist()) == {"gt/gt.txt", "gt/labels.txt"}
    # Clips are references into the source video; segmenting writes no video files.
    for c in seg["clips"]:
        assert c["writer"] == "reference" and c["file"] is None
        assert abs(c["end_s"] - c["end_frame"] / c["fps"]) < 1e-6
    assert not (work / "clips").exists()

    # Event labels are only proposed until a person accepts them.
    props = load_review(work)
    assert props and all(p["status"] == "proposed" and p["reason"] for p in props)

    # Datasheet and store record.
    ds = json.loads((work / "datasheet.json").read_text())
    assert ds["release_id"] == rel["release_id"]
    assert (work / "datasheet.md").read_text().startswith("# Datasheet: synthetic")
    assert len(ds["provenance"]["videos"]) == 4 and all(len(v["sha256"]) == 64 for v in ds["provenance"]["videos"])
    assert ctx.store.get("dataset_release", rel["release_id"])["release_id"] == rel["release_id"]
    assert ctx.log.verify()["ok"]

    # Re-running in place is fully cached and gives the same id.
    rel2 = run_data_pipeline(ctx, mpath, tmp / "out")
    assert rel2["release_id"] == rel["release_id"]
    assert all(v == "cached" for k, v in rel2["stages"].items() if k != "release")

    # A fresh output folder reproduces the same content hash.
    rel3 = run_data_pipeline(None, mpath, tmp / "out_again")
    assert rel3["release_id"] == rel["release_id"]

    # A human decision changes the release, and only through the review queue.
    pid = props[0]["proposal_id"]
    with pytest.raises(ValueError):
        apply_review(work, accept=[pid], reviewer="")
    apply_review(work, accept=[pid], reviewer="tamkeen", note="clear fast motion")
    assert {p["proposal_id"]: p["status"] for p in load_review(work)}[pid] == "accepted"
    rel4 = run_data_pipeline(ctx, mpath, tmp / "out", stages="release")
    assert rel4["release_id"] != rel["release_id"]
    assert rel4["counts"]["proposals"]["accepted"] == 1


def test_split_frozen_when_new_footage_arrives(setup):
    tmp, mpath = setup
    out = run_data_pipeline(None, mpath, tmp / "out", stages="ingest,gate,quality,segment,split")
    work = Path(out["dir"])
    before = json.loads((work / "stages" / "split.json").read_text())["result"]["groups"]
    m = yaml.safe_load(mpath.read_text())
    make_video(tmp / "videos" / "a_cam4.mp4", seed=9)
    m["videos"].append({"path": str(tmp / "videos" / "a_cam4.mp4"), "site": "A", "camera_id": "cam4",
                        "start_time": "2026-09-03T09:00:00+05:00", "consent": "granted",
                        "licence": "x", "allowed_uses": ["research"]})
    mpath.write_text(yaml.safe_dump(m))
    run_data_pipeline(None, mpath, tmp / "out", stages="ingest,gate,quality,segment,split")
    after = json.loads((work / "stages" / "split.json").read_text())["result"]["groups"]
    for g, s in before.items():
        assert after[g] == s
    assert len(after) == len(before) + 1


def test_missing_footage_reported_clearly(tmp_path: Path):
    m = {"name": "empty", "videos": [{"path": "nowhere/*.mp4", "consent": "granted", "licence": "x", "allowed_uses": ["research"]}]}
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(m))
    with pytest.raises(DataPipelineError, match="nowhere/\\*.mp4"):
        run_data_pipeline(None, p, tmp_path / "out")


def test_stage_prerequisite_error(setup):
    tmp, mpath = setup
    with pytest.raises(DataPipelineError, match="needs the output"):
        run_data_pipeline(None, mpath, tmp / "fresh", stages="split")


def test_invalid_consent_value(tmp_path: Path):
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump({"videos": [{"path": "x.mp4", "consent": "maybe"}]}))
    with pytest.raises(DataPipelineError, match="consent"):
        run_data_pipeline(None, p, tmp_path / "out")


def test_public_dataset_agreement_gate(tmp_path: Path):
    root = tmp_path / "prcc"
    root.mkdir()
    (root / "a.jpg").write_bytes(b"x")
    vids = tmp_path / "v"
    vids.mkdir()
    make_video(vids / "c.mp4")
    m = {
        "name": "pub",
        "videos": [{"path": str(vids / "c.mp4"), "consent": "granted", "licence": "x", "allowed_uses": ["research"], "camera_id": "c"}],
        "datasets": [
            {"name": "prcc", "root": str(root), "licence": "agreement", "allowed_uses": ["research"], "requires_agreement": True},
            {"name": "market1501", "root": str(tmp_path / "absent"), "licence": "research use", "allowed_uses": ["research"]},
        ],
    }
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(m))
    out = run_data_pipeline(None, p, tmp_path / "out", stages="ingest,gate")
    gate = json.loads((Path(out["dir"]) / "stages" / "gate.json").read_text())["result"]
    d = {x["name"]: x for x in gate["datasets"]}
    assert d["prcc"]["decision"] == "refused" and "agreement" in d["prcc"]["reason"]
    assert d["market1501"]["decision"] == "admitted" and d["market1501"]["present"] is False


def test_plan_clips_tail_merge():
    assert plan_clips(25, 10, 1.0, 0.6) == [(0, 10), (10, 25)]
    assert plan_clips(26, 10, 1.0, 0.5) == [(0, 10), (10, 20), (20, 26)]
    assert plan_clips(0, 10, 1.0, 0.5) == []


def test_motion_annotator_tracks_one_object(tmp_path: Path):
    p = make_video(tmp_path / "v.mp4", n_frames=20)
    cap = cv2.VideoCapture(str(p))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    rows = MotionAnnotator().annotate(frames, 10.0)
    assert len({r.track_id for r in rows}) == 1
    assert all(r.frame >= 2 for r in rows)
    xs = [r.x for r in sorted(rows, key=lambda r: r.frame)]
    assert xs[-1] > xs[0]


def test_grounded_sam2_is_constructible_and_fails_at_start_without_models():
    ann = make_annotator("grounded_sam2")
    assert isinstance(ann, GroundedSAM2Annotator)
    with pytest.raises((RuntimeError, FileNotFoundError)):
        ann.start(10.0, (60, 200))


def test_restoration_bakeoff_prefers_helpful_method():
    dark = [np.full((32, 32, 3), 20, np.uint8) for _ in range(3)]
    for f in dark:
        cv2.rectangle(f, (8, 8), (20, 20), (35, 35, 35), -1)
    score = lambda frames: float(np.mean([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for f in frames]))
    res = run_restoration_bakeoff(dark, [NoRestorer(), ClaheLowLight()], score)
    assert res["winner"] == "clahe_lowlight" and res["methods"]["clahe_lowlight"]["gain"] > 0
    flat = lambda frames: 1.0
    assert run_restoration_bakeoff(dark, [ClaheLowLight()], flat)["winner"] == "none"


def test_opencv_segment_fallback_and_review_cli(setup, monkeypatch):
    from typer.testing import CliRunner

    from parallax.cli.data_cmd import data_app
    from parallax.pipelines.data import segment as seg_mod

    tmp, mpath = setup
    monkeypatch.setattr(seg_mod.shutil, "which", lambda name: None)  # pretend ffmpeg is not installed
    m = yaml.safe_load(mpath.read_text())
    m["videos"] = m["videos"][:1]
    m["segment"]["write_proxies"] = True
    mpath.write_text(yaml.safe_dump(m))
    rel = run_data_pipeline(None, mpath, tmp / "out_cv")
    work = Path(rel["dir"])
    clips = json.loads((work / "stages" / "segment.json").read_text())["result"]["clips"]
    assert clips and all(c["writer"] == "opencv" and (work / c["file"]).exists() for c in clips)
    cap = cv2.VideoCapture(str(work / clips[0]["file"]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == clips[0]["end_frame"] - clips[0]["start_frame"]
    cap.release()

    runner = CliRunner()
    res = runner.invoke(data_app, ["review", "--release", str(work)])
    assert res.exit_code == 0 and "awaiting a decision" in res.output
    pid = load_review(work)[0]["proposal_id"]
    res = runner.invoke(data_app, ["review", "--release", str(work), "--reject", pid])
    assert res.exit_code == 2  # a reviewer name is required
    res = runner.invoke(data_app, ["review", "--release", str(work), "--reject", pid, "--reviewer", "sana"])
    assert res.exit_code == 0 and "rejected by sana" in res.output
    assert {p["proposal_id"]: p["status"] for p in load_review(work)}[pid] == "rejected"


def test_clahe_restore_stage_keeps_original(setup):
    tmp, mpath = setup
    m = yaml.safe_load(mpath.read_text())
    m["videos"] = m["videos"][:1]
    m["restore"] = {"method": "clahe_lowlight"}
    m["annotate"]["input"] = "restored"
    mpath.write_text(yaml.safe_dump(m))
    src = Path(m["videos"][0]["path"])
    before = src.read_bytes()
    rel = run_data_pipeline(None, mpath, tmp / "out_clahe")
    work = Path(rel["dir"])
    restore = json.loads((work / "stages" / "restore.json").read_text())["result"]
    (vid, info), = restore["videos"].items()
    assert info["derived"] and info["method"] == "clahe_lowlight" and (work / info["path"]).exists()
    assert json.loads((work / info["path"]).with_suffix(".label.json").read_text())["source_sha256"] == info["source_sha256"]
    assert src.read_bytes() == before
    assert json.loads((work / "stages" / "annotate.json").read_text())["result"]["input"] == "restored"


def test_manifest_camera_and_time_from_filename(tmp_path: Path):
    from parallax.pipelines.data.manifest import load_manifest

    d = tmp_path / "v"
    d.mkdir()
    for n in ("cam01_20260901T090000.mp4", "gate-east_2026-09-02.mp4", "lobby.mp4"):
        (d / n).write_bytes(b"x")
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump({"timezone": "+05:00", "videos": [{
        "path": str(d / "*.mp4"), "camera_id": "{camera}", "start_time": "from_filename",
        "start_time_fallback": "2026-01-01T00:00:00+05:00", "consent": "granted", "licence": "x", "allowed_uses": ["research"]}]}))
    got = {v.camera_id: v.start_time.isoformat() for v in load_manifest(p).videos}
    assert got == {"cam01": "2026-09-01T09:00:00+05:00", "gate-east": "2026-09-02T00:00:00+05:00",
                   "lobby": "2026-01-01T00:00:00+05:00"}
