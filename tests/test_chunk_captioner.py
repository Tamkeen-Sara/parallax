"""The chunk captioner: pieces, sampled frames, resumable captions and the chunks field.

CPU only, no network, no model: a fixed captioner and a fake vision language model stand in for Qwen3-VL.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from parallax.pipelines.annotation.backends import CampusDataRefused, RecordedBackend
from parallax.pipelines.annotation.chunks import (ChunkSampler, FixedCaptioner, TransformersCaptioner, attach_all, attach_chunks,
                                                  caption_batch, captions_by_record, frame_times, plan_chunks)
from parallax.pipelines.annotation.engine import run_task
from parallax.pipelines.annotation.event_record import build_record, scene_summary, track_summary
from parallax.pipelines.annotation.kaggle_batch import export_batch, run_batch_dir, spread
from parallax.pipelines.annotation.spec import load_spec
from parallax.pipelines.data.common import read_jsonl
from tests.test_annotation_engine import make_ctx

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "configs" / "annotation" / "prompts"


def make_video(path: Path, seconds: int = 12, fps: int = 5) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for i in range(seconds * fps):
        img = np.full((48, 64, 3), 30, np.uint8)
        cv2.rectangle(img, (i % 50, 10), (i % 50 + 8, 40), (200, 200, 200), -1)
        w.write(img)
    w.release()
    return path


def clip_record(video_id: str, start_s: float, end_s: float, data_class: str = "public") -> dict:
    t = track_summary(f"cam:{video_id}:1", "cam", [(0.0, 5, 5, 20, 40), (1.0, 9, 5, 24, 40), (2.0, 12, 5, 27, 40)], 5.0)
    ref = {"clip_id": f"{video_id}_{start_s}", "video_id": video_id, "start_s": start_s, "end_s": end_s}
    return build_record("clip", [ref], scene_summary("cam", "demo", None), [t], data_class, "demo")


def test_plan_chunks_cuts_and_merges_a_short_tail():
    assert plan_chunks(10, 5) == [(0.0, 5.0), (5.0, 10.0)]
    assert plan_chunks(11, 5) == [(0.0, 5.0), (5.0, 11.0)]  # a 1 second tail is merged into the previous piece
    assert plan_chunks(3, 5) == [(0.0, 3.0)]
    assert plan_chunks(0, 5) == []
    assert frame_times(0, 4, 2) == [1.0, 3.0]
    assert spread(list(range(8)), 4) == [1, 3, 5, 7] and spread([1, 2], 4) == [1, 2] and spread([1, 2, 3], None) == [1, 2, 3]


@pytest.fixture()
def batch(tmp_path):
    video = make_video(tmp_path / "v1.avi")
    records = [clip_record("v1", 0.0, 10.0), clip_record("v1", 2.0, 12.0)]
    sampler = ChunkSampler(lambda ref: video, chunk_s=5.0, frames_per_chunk=3)
    out = export_batch([load_spec(ROOT / "configs/annotation/tasks/event_anomaly_vlm.yaml")], records, tmp_path / "batch",
                       images=sampler.images, prompt_dir=PROMPTS, extra_fields=sampler.extra_fields,
                       extra_prompts=["chunk_caption.txt"])
    return tmp_path, records, out


def test_export_stores_frames_per_piece_and_the_caption_prompt(batch):
    tmp, records, out = batch
    rows = read_jsonl(Path(out["dir"]) / "records.jsonl")
    assert out["images"] == 2 * 2 * 3
    for r in rows:
        assert [p["index"] for p in r["chunk_plan"]] == [0, 1]
        assert all(len(p["images"]) == 3 for p in r["chunk_plan"])
        assert all((Path(out["dir"]) / f).exists() for p in r["chunk_plan"] for f in p["images"])
    assert (Path(out["dir"]) / "prompts" / "chunk_caption.txt").exists()


def test_captions_are_written_and_attached_to_the_chunks_field(batch):
    tmp, records, out = batch
    cap = FixedCaptioner("One person walks left to right.")
    counts = caption_batch(out["dir"], tmp / "chunks.jsonl", cap, "pv1")
    assert counts["captioned"] == 4 and cap.calls == 4
    lines = read_jsonl(tmp / "chunks.jsonl")
    assert {(c["record_id"], c["index"]) for c in lines} == {(r["record_id"], i) for r in records for i in (0, 1)}
    new = attach_all(records, tmp / "chunks.jsonl")
    assert [c["text"] for c in new[0]["chunks"]] == ["One person walks left to right."] * 2
    assert [(c["start_s"], c["end_s"]) for c in new[0]["chunks"]] == [(0.0, 5.0), (5.0, 10.0)]
    assert new[0]["record_id"] != records[0]["record_id"]
    assert new[0]["built_by"]["chunks"]["source_record_id"] == records[0]["record_id"]
    # The same captions give the same ids anywhere, and nothing but chunks and built_by changed.
    again = attach_chunks(records[0], captions_by_record(tmp / "chunks.jsonl")[records[0]["record_id"]])
    assert again["record_id"] == new[0]["record_id"]
    skip = ("record_id", "chunks", "built_by")
    assert {k: v for k, v in new[0].items() if k not in skip} == {k: v for k, v in records[0].items() if k not in skip}
    assert attach_chunks(records[0], []) is records[0]


def test_caption_step_resumes_without_repeating_work(batch):
    tmp, records, out = batch
    caption_batch(out["dir"], tmp / "full.jsonl", FixedCaptioner())
    lines = read_jsonl(tmp / "full.jsonl")
    (tmp / "part.jsonl").write_text("\n".join(json.dumps(x) for x in lines[:3]) + "\n")
    cap = FixedCaptioner()
    counts = caption_batch(out["dir"], tmp / "again.jsonl", cap, resume_paths=[tmp / "part.jsonl"])
    assert cap.calls == 1 and counts["skipped_done"] == 3 and counts["captioned"] == 1
    assert len(read_jsonl(tmp / "again.jsonl")) == 4
    cap2 = FixedCaptioner()
    caption_batch(out["dir"], tmp / "again.jsonl", cap2)
    assert cap2.calls == 0


def test_campus_records_are_never_exported_or_captioned_on_kaggle(tmp_path, monkeypatch):
    video = make_video(tmp_path / "v.avi")
    sampler = ChunkSampler(lambda ref: video)
    with pytest.raises(CampusDataRefused):
        export_batch([], [clip_record("v", 0, 10, "campus")], tmp_path / "b", images=sampler.images, prompt_dir=PROMPTS)
    out = export_batch([], [clip_record("v", 0, 10)], tmp_path / "b2", images=sampler.images, prompt_dir=PROMPTS,
                       extra_fields=sampler.extra_fields)
    rows = read_jsonl(Path(out["dir"]) / "records.jsonl")
    rows[0]["data_class"] = "campus"
    (Path(out["dir"]) / "records.jsonl").write_text(json.dumps(rows[0]) + "\n")
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    cap = FixedCaptioner()
    counts = caption_batch(out["dir"], tmp_path / "c.jsonl", cap)
    assert counts["refused"] == 2 and cap.calls == 0


class FakeVLM:
    """Stands in for the transformers backend: ``complete`` writes captions, ``run`` answers task steps."""

    def __init__(self):
        self.completed = 0
        self.seen_chunks = []

    def complete(self, model_name, prompt, images=None, max_tokens=300):
        self.completed += 1
        assert "Never describe faces" in prompt and len(images) == 3
        return "  A person walks\nacross the frame.  "

    def run(self, step, view, record, labels, role="proposer", images=None, task=""):
        self.seen_chunks.append(view.get("chunks"))
        if role == "judge":
            return {"verdict": "accept", "reason": "fake", "confidence": 0.8}
        return {"label": "normal", "reason": "fake", "confidence": 0.7}


def test_kernel_entry_captions_then_answers_on_chunked_records_and_the_engine_replays_them(batch):
    tmp, records, out = batch
    vlm = FakeVLM()
    res = run_batch_dir(out["dir"], tmp / "work", backend=vlm)
    assert res["chunks"]["captioned"] == 4 and vlm.completed == 4
    # The model proposer was shown the chunk text, which is what the anomaly spec requires.
    assert all(c and c[0]["text"] == "A person walks across the frame." for c in vlm.seen_chunks)
    chunked = attach_all(records, tmp / "work" / "chunks.jsonl")
    answers = read_jsonl(tmp / "work" / "answers.jsonl")
    assert {a["record_id"] for a in answers} == {r["record_id"] for r in chunked}
    assert {a["role"] for a in answers} == {"proposer", "judge"}
    # Local replay: the engine reads the same answers by the same ids.
    spec = load_spec(ROOT / "configs/annotation/tasks/event_anomaly_vlm.yaml")
    rec = RecordedBackend.from_jsonl(tmp / "work" / "answers.jsonl")
    got = run_task(make_ctx(tmp), spec, chunked, backends={"proposer": rec, "judge": rec})
    assert got["counts"]["items"] == 2 and got["counts"]["awaiting_review"] == 2
    # Resuming a finished run repeats nothing.
    vlm2 = FakeVLM()
    (tmp / "batch" / "resume").mkdir()
    for name in ("chunks.jsonl", "answers.jsonl"):
        (tmp / "batch" / "resume" / name).write_text((tmp / "work" / name).read_text())
    run_batch_dir(out["dir"], tmp / "work2", backend=vlm2)
    assert vlm2.completed == 0 and vlm2.seen_chunks == []
    assert read_jsonl(tmp / "work2" / "answers.jsonl") == read_jsonl(tmp / "work" / "answers.jsonl")


def test_transformers_captioner_cleans_the_reply():
    cap = TransformersCaptioner(FakeVLM(), "Qwen/Qwen3-VL-4B-Instruct", PROMPTS / "chunk_caption.txt")
    assert cap.caption([None] * 3, 0.0, 5.0) == "A person walks across the frame."


def test_a_model_failure_on_one_item_becomes_a_recorded_unsure_answer(batch):
    class Failing(FakeVLM):
        def run(self, step, view, record, labels, role="proposer", images=None, task=""):
            if role == "judge":
                raise RuntimeError("CUDA out of memory")
            return super().run(step, view, record, labels, role, images, task)

    tmp, records, out = batch
    run_batch_dir(out["dir"], tmp / "work", backend=Failing())
    judged = [a["output"] for a in read_jsonl(tmp / "work" / "answers.jsonl") if a["role"] == "judge"]
    assert judged and all(j["verdict"] == "unsure" and j["model_error"] for j in judged)


def test_long_track_lists_are_cut_in_the_prompt():
    from parallax.pipelines.annotation.backends import MAX_LIST, _shorten

    cut = _shorten({"tracks[].duration_s": list(range(100))})["tracks[].duration_s"]
    assert len(cut) == MAX_LIST + 1 and "70 more" in cut[-1]
