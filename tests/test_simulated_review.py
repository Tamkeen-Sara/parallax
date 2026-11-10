"""The simulated annotator and the annotation measurements (plan Task 1.6)."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from parallax.cli.data_cmd import data_app
from parallax.pipelines.data.annotate import DECISIONS_FILE, QUEUE_FILE, apply_review, load_review, review_status_counts
from parallax.pipelines.data.common import read_jsonl, write_jsonl
from parallax.pipelines.data.measure import cohen_kappa, expected_kappa_vs_gold
from parallax.pipelines.data.simulate import LABEL_SPACE, gold_label, load_truth, simulate_review

CLASSES = ["fall", "fight", "running", "loitering"]


def make_release(tmp: Path, n: int, seed: int = 7) -> tuple[Path, list[dict], dict[str, str]]:
    """A review queue of n proposals with truth: half correct, a quarter normal, a quarter another class."""
    rng = random.Random(seed)
    rel = tmp / "release"
    proposals, truths, expected = [], [], {}
    for i in range(n):
        kind = rng.choice(CLASSES)
        r = rng.random()
        truth = kind if r < 0.5 else ("normal" if r < 0.75 else rng.choice([c for c in CLASSES if c != kind]))
        pid = f"prop-{i:05d}"
        clip = f"clip{i:05d}"
        proposals.append({"proposal_id": pid, "clip_id": clip, "kind": kind, "track_ids": [1], "frame_start": 10,
                          "frame_end": 40, "reason": "test", "proposed_by": "motion", "status": "proposed"})
        if truth != "normal":
            truths.append({"type": "anomaly", "class": truth, "severity": "medium",
                           "source": {"clip_id": clip, "start_frame": 12, "end_frame": 45}})
        expected[pid] = truth
    write_jsonl(rel / QUEUE_FILE, proposals)
    truth_file = tmp / "truth.jsonl"
    write_jsonl(truth_file, truths)
    return rel, load_truth(truth_file), expected


def test_zero_error_gives_perfect_agreement_and_exact_action_counts(tmp_path):
    rel, truths, expected = make_release(tmp_path, 400)
    res = simulate_review(rel, truths, error_rate=0.0, seed=1)
    m = res["metrics"]
    assert m["gold_accuracy"] == 1.0 and m["kappa_vs_gold"] == 1.0
    proposals = {p["proposal_id"]: p["kind"] for p in read_jsonl(rel / QUEUE_FILE)}
    want = Counter("accepted" if expected[p] == k else ("rejected" if expected[p] == "normal" else "edited")
                   for p, k in proposals.items())
    assert m["actions"] == dict(want)
    assert m["accepted_when_wrong"] == 0
    assert abs(m["proposer_accuracy"] - want["accepted"] / 400) < 1e-9
    # The decisions went through the review queue like a person's and the release counts agree.
    assert review_status_counts(rel) == {"proposed": 0, **dict(want)}
    final = {p["proposal_id"]: p["final_label"] for p in load_review(rel)}
    assert all(final[p] == (None if t == "normal" else t) for p, t in expected.items())
    assert all(d["simulated"] and d["seconds"] > 0 for d in read_jsonl(rel / DECISIONS_FILE))
    assert len(read_jsonl(rel / "annotations" / "simulated_review_sim-annotator.jsonl")) == 400


def test_ten_percent_error_gives_kappa_in_the_expected_range(tmp_path):
    rel, truths, expected = make_release(tmp_path, 3000)
    res = simulate_review(rel, truths, error_rate=0.10, seed=3, write=False)
    m = res["metrics"]
    # Labels never seen in gold still count, because the annotator can choose them by mistake.
    gold = Counter(expected.values())
    expected_kappa = expected_kappa_vs_gold({lab: gold.get(lab, 0) for lab in LABEL_SPACE}, 0.10)
    assert 0.80 < expected_kappa < 0.90
    assert abs(m["gold_accuracy"] - 0.90) < 0.02
    assert abs(m["kappa_vs_gold"] - expected_kappa) < 0.03, (m["kappa_vs_gold"], expected_kappa)
    assert not (rel / DECISIONS_FILE).exists(), "write=False must not record decisions"


def test_same_seed_same_answers(tmp_path):
    rel, truths, _ = make_release(tmp_path, 200)
    a = simulate_review(rel, truths, 0.2, seed=5, write=False)["rows"]
    b = simulate_review(rel, truths, 0.2, seed=5, write=False)["rows"]
    assert a == b


def test_gold_label_uses_overlap_on_the_same_clip():
    truths = [{"class": "fall", "source": {"clip_id": "c1", "start_frame": 100, "end_frame": 200}},
              {"class": "fight", "source": {"clip_id": "c2", "start_frame": 0, "end_frame": 50}}]
    prop = {"clip_id": "c1", "frame_start": 90, "frame_end": 150}
    assert gold_label(prop, truths) == "fall"
    assert gold_label({**prop, "frame_start": 0, "frame_end": 99}, truths) == "normal"
    assert gold_label({**prop, "frame_end": 250}, truths, min_overlap=0.9) == "normal"


def test_kappa_basics():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(list("abab"), list("aabb"))) < 1e-9
    assert expected_kappa_vs_gold({"a": 1, "b": 1}, 0.0) == pytest.approx(1.0)


def test_edit_needs_a_schema_class_and_one_decision_per_proposal(tmp_path):
    rel, _, _ = make_release(tmp_path, 3)
    with pytest.raises(ValueError, match="schema anomaly class"):
        apply_review(rel, edit={"prop-00000": "dancing"}, reviewer="sana")
    with pytest.raises(ValueError, match="more than one decision"):
        apply_review(rel, accept=["prop-00000"], edit={"prop-00000": "fall"}, reviewer="sana")


def test_cli_dry_run_and_write(tmp_path):
    rel, _, _ = make_release(tmp_path, 50)
    runner = CliRunner()
    args = ["simulate-review", "--release", str(rel), "--truth", str(tmp_path / "truth.jsonl"), "--error-rate", "0"]
    res = runner.invoke(data_app, args + ["--dry-run"])
    assert res.exit_code == 0 and "gold accuracy 1.000" in res.output and "not annotation results" in res.output
    assert not (rel / DECISIONS_FILE).exists()
    assert runner.invoke(data_app, args).exit_code == 0
    assert runner.invoke(data_app, args).output.strip() == "nothing awaiting review"
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"type": "anomaly", "class": "dancing", "severity": "low",
                               "source": {"clip_id": "c", "start_frame": 0, "end_frame": 1}}) + "\n")
    res = runner.invoke(data_app, ["simulate-review", "--release", str(rel), "--truth", str(bad)])
    assert res.exit_code == 2 and "dancing" in res.output


def test_review_cli_edit(tmp_path):
    rel, _, _ = make_release(tmp_path, 2)
    runner = CliRunner()
    res = runner.invoke(data_app, ["review", "--release", str(rel), "--edit", "prop-00000=fight", "--reviewer", "sana"])
    assert res.exit_code == 0 and "edited as fight by sana" in res.output
    assert {p["proposal_id"]: p["final_label"] for p in load_review(rel)}["prop-00000"] == "fight"
    res = runner.invoke(data_app, ["review", "--release", str(rel), "--edit", "prop-00001", "--reviewer", "sana"])
    assert res.exit_code == 2 and "ID=CLASS" in res.output
