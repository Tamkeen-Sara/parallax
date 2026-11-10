"""Public-data measurement of the label tasks: clip gold, the anomaly metrics and the text measure.

CPU only, no network. Synthetic videos stand in for Avenue and Le2i.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from parallax.pipelines.annotation.anomaly_eval import binary_correct, measure_anomaly, wilson
from parallax.pipelines.annotation.backends import RecordedBackend
from parallax.pipelines.annotation.engine import run_task
from parallax.pipelines.annotation.public_clips import avenue_clips, le2i_clips
from parallax.pipelines.annotation.spec import load_spec
from parallax.pipelines.annotation.text_measure import best_scores, compare, content_words, forbidden_terms, scores
from tests.test_annotation_engine import make_ctx

ROOT = Path(__file__).resolve().parents[1]


def write_video(path: Path, frames: int, fps: int) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (128, 96))
    for i in range(frames):
        img = np.full((96, 128, 3), 40, np.uint8)
        if i > 3:
            cv2.rectangle(img, (5 + i % 80, 20), (25 + i % 80, 80), (220, 220, 220), -1)
        w.write(img)
    w.release()


def test_avenue_windows_get_gold_only_when_the_annotation_is_clear(tmp_path):
    root = tmp_path / "avenue"
    (root / "testing_videos").mkdir(parents=True)
    write_video(root / "testing_videos" / "01.avi", 150, 5)  # three 10 second windows of 50 frames
    # Window 1 has no abnormal frame, window 2 has 30 (clear), window 3 has 5 (ambiguous, left out).
    labels = [0] * 50 + [1] * 30 + [0] * 20 + [1] * 5 + [0] * 45
    (root / "frame_labels.csv").write_text("video,frame,label\n" + "\n".join(f"1,{i},{v}" for i, v in enumerate(labels)) + "\n")
    records, gold, meta = avenue_clips(root, 10.0)
    assert [gold[r["record_id"]]["gold"] for r in records] == ["normal", "unknown"]
    assert meta["left_out_ambiguous_windows"] == 1
    assert all(r["data_class"] == "public" and r["dataset"] == "cuhk_avenue" for r in records)
    assert records[1]["tracks"] and records[1]["scene"]["baseline"]["fast_speed_px_s"] == round(0.39 * 128)


def test_le2i_windows_get_fall_gold_from_the_fall_frame_range(tmp_path):
    root = tmp_path / "le2i"
    (root / "home_01").mkdir(parents=True)
    write_video(root / "home_01" / "video_01.avi", 100, 10)  # two 5 second windows of 50 frames
    (root / "home_01" / "video_01.txt").write_text("60\n80\n1,1,5,5,20,40\n")
    (root / "home_01" / "video_02.txt").write_text("0\n0\n")
    write_video(root / "home_01" / "video_02.avi", 100, 10)
    records, gold, _ = le2i_clips(root, 5.0)
    assert [gold[r["record_id"]]["gold"] for r in records] == ["normal", "fall", "normal", "normal"]


def test_wilson_interval_and_binary_scale():
    lo, hi = wilson(8, 10)
    assert 0.4 < lo < 0.5 and 0.9 < hi < 1.0 and wilson(0, 0) is None
    assert binary_correct("running", "unknown") and binary_correct("normal", "normal")
    assert not binary_correct("unsure", "normal") and not binary_correct("normal", "fall") and not binary_correct("fall", "normal")


def test_anomaly_measurement_counts_proposer_and_judge_per_gold_class(tmp_path):
    from tests.test_chunk_captioner import clip_record

    ctx = make_ctx(tmp_path)
    spec = load_spec(ROOT / "configs/annotation/tasks/event_anomaly_vlm.yaml")
    records = [clip_record("v", float(i), float(i) + 10) for i in range(6)]
    gold = {r["record_id"]: {"gold": g, "dataset": "d"} for r, g in zip(records, ["fall", "fall", "fall", "normal", "normal", "normal"])}
    proposals = ["fall", "normal", "fall", "normal", "fall", "unsure"]
    verdicts = ["accept", "accept", "reject", "accept", "accept", "unsure"]
    answers = {}
    for r, p, v in zip(records, proposals, verdicts):
        answers[("event_anomaly_vlm", r["record_id"], "proposer")] = {"label": p, "reason": "", "confidence": 0.7}
        answers[("event_anomaly_vlm", r["record_id"], "judge")] = {"verdict": v, "reason": "", "confidence": 0.7}
    rec = RecordedBackend(answers)
    run_task(ctx, spec, records, backends={"proposer": rec, "judge": rec})
    gold = {k: {**v, "record_id": k} for k, v in gold.items()}
    m = measure_anomaly(ctx, "event_anomaly_vlm", gold)
    assert m["items"] == 6
    # Correct: items 0 and 2 (fall flagged) and 3 (normal kept); item 1 missed, 4 a false alarm, 5 abstained.
    assert m["proposer"]["accuracy"]["k"] == 3
    assert m["proposer"]["by_gold_class"]["fall"]["k"] == 2 and m["proposer"]["by_gold_class"]["normal"]["k"] == 1
    assert m["proposer"]["recall_of_abnormal"]["k"] == 2 and m["proposer"]["precision_of_flagged"]["k"] == 2
    assert m["proposer"]["abstain_rate"]["k"] == 1
    # Judge: wrong proposals ruled on are items 1 (accepted) and 4 (accepted), so false accept 2 of 2; right ones are 0, 2 (rejected), 3.
    assert m["judge"]["false_accept_rate"] == {"k": 2, "n": 2, "rate": 1.0, "ci95": wilson(2, 2)}
    assert m["judge"]["false_reject_rate"]["k"] == 1 and m["judge"]["unsure_rate"]["k"] == 1
    assert m["auto_accept_allowed"] is False
    exact = measure_anomaly(ctx, "event_anomaly_vlm", gold, exact=True)
    assert exact["proposer"]["accuracy"]["k"] == 3 and exact["scale"] == "exact class"


def test_text_measure_separates_the_right_person_from_another():
    a = "a man in a black coat and blue jeans carrying a red backpack"
    b = "The man wears a black coat, blue trousers and has a red bag."
    c = "A woman in a white dress with a yellow scarf"
    assert content_words("Grey T-shirt") == ["gray", "tshirt"]
    assert scores(a, a) == {"word_f1": 1.0, "colour_f1": 1.0, "garment_f1": 1.0}
    assert scores(a, b)["colour_f1"] > scores(a, c)["colour_f1"] and scores(a, b)["word_f1"] > scores(a, c)["word_f1"]
    assert best_scores(a, [c, b]) == scores(a, b) or best_scores(a, [c, b])["word_f1"] >= scores(a, b)["word_f1"]
    res = compare([(a, [b]), (c, ["a lady with a white dress and yellow scarf"]), ("a boy in a green hoodie and gray pants", ["green hoodie, gray pants, black shoes"])])
    assert res["win_rate_word_f1"] == 1.0 and res["own_references"]["word_f1"] > res["other_persons_references"]["word_f1"]
    assert forbidden_terms("a smiling man with a happy face") == ["face", "smil", "happy"]
    assert forbidden_terms(a) == []
