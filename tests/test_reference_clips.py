"""Reference clips: segment and annotate on a mock footage tree write nothing outside the work area."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import pytest
import yaml

from parallax.core.footage import FootageGuard, FootageWriteRefused, snapshot_tree
from parallax.pipelines.data import DataPipelineError, run_data_pipeline
from parallax.pipelines.data.clips import ClipRef, materialise
from tests.test_data_pipeline import make_video


def tree_bytes(root: Path, exclude: Path) -> dict[str, tuple[int, int]]:
    """Snapshot of everything under root except the work area."""
    ex = exclude.resolve()
    return {p: v for p, v in snapshot_tree(root).items()
            if not ((root / p).resolve() == ex or ex in (root / p).resolve().parents)}


@pytest.fixture()
def campus_like(tmp_path: Path):
    footage = tmp_path / "footage"
    for cam, seed in (("F01", 1), ("F02", 2)):
        (footage / cam / "17-09-2026").mkdir(parents=True)
        make_video(footage / cam / "17-09-2026" / f"{cam}_20260917083000.mp4", seed=seed)
    manifest = {
        "name": "campus-mock", "timezone": "+05:00", "footage_roots": [str(footage)],
        "videos": [{"path": str(footage / "*" / "*" / "*.mp4"), "site": "seecs", "camera_id": "{camera}",
                    "start_time": "from_filename", "consent": "granted", "licence": "NUST internal research",
                    "allowed_uses": ["research"]}],
        "segment": {"clip_seconds": 2.0, "min_clip_seconds": 0.5},
        "split": {"gold_seed_clips": 1, "audit_fraction": 0.25},
        "annotate": {"annotator": "motion", "events": {"fast_speed_px_s": 20.0, "loiter_seconds": 100}},
    }
    mpath = tmp_path / "manifest.yaml"
    mpath.write_text(yaml.safe_dump(manifest))
    return tmp_path, footage, mpath


def test_segment_and_annotate_write_nothing_outside_work(campus_like):
    tmp, footage, mpath = campus_like
    out = tmp / "work"
    before = tree_bytes(tmp, out)
    res = run_data_pipeline(None, mpath, out, stages="ingest,gate,segment,split,annotate")
    work = Path(res["dir"])
    assert tree_bytes(tmp, out) == before, "a stage wrote or changed a file outside the work area"
    seg = json.loads((work / "stages" / "segment.json").read_text())["result"]
    assert seg["count"] == 4 and all(c["file"] is None for c in seg["clips"])
    ann = json.loads((work / "stages" / "annotate.json").read_text())["result"]
    assert len(ann["clips"]) == 4
    assert not list(work.rglob("*.mp4")), "no video copy should exist in the work area either"


def test_materialise_writes_a_proxy_only_in_the_work_area(campus_like):
    tmp, footage, mpath = campus_like
    out = tmp / "work"
    res = run_data_pipeline(None, mpath, out, stages="ingest,gate,segment")
    work = Path(res["dir"])
    clip = json.loads((work / "stages" / "segment.json").read_text())["result"]["clips"][1]
    ingest = json.loads((work / "stages" / "ingest.json").read_text())["result"]
    src = next(v["path"] for v in ingest["videos"] if v["video_id"] == clip["video_id"])
    before = snapshot_tree(footage)
    proxy = materialise(clip, work, src, max_width=80)
    assert proxy.is_relative_to(work.resolve()) and proxy.exists()
    cap = cv2.VideoCapture(str(proxy))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == clip["end_frame"] - clip["start_frame"]
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 80
    cap.release()
    assert snapshot_tree(footage) == before
    assert ClipRef.from_clip(clip) == ClipRef(clip["video_id"], clip["start_s"], clip["end_s"])
    # Without a guard, the source video's own folder is protected; with the run's guard, the whole root.
    with pytest.raises(FootageWriteRefused):
        materialise(clip, Path(src).parent / "work", src)
    with pytest.raises(FootageWriteRefused):
        materialise(clip, footage / "F01" / "work", src, guard=FootageGuard.for_roots([footage]))
    assert snapshot_tree(footage) == before


def test_pipeline_refuses_output_inside_footage(campus_like):
    tmp, footage, mpath = campus_like
    with pytest.raises(DataPipelineError, match="read only"):
        run_data_pipeline(None, mpath, footage / "releases", stages="ingest")
    assert not (footage / "releases").exists()
    # The folder of a source video is protected even when footage_roots is not listed.
    m = yaml.safe_load(mpath.read_text())
    m.pop("footage_roots")
    mpath.write_text(yaml.safe_dump(m))
    with pytest.raises(DataPipelineError, match="read only"):
        run_data_pipeline(None, mpath, footage / "F01" / "17-09-2026" / "out", stages="ingest")
