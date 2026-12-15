"""The P4 site A loop: Module 2's pairwise decision, the threshold refit, the fold split and the pair sample."""

import importlib.util
import random
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("p4_loop", Path(__file__).resolve().parents[1] / "scripts/p4_site_a_loop.py")
loop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loop)


def test_tally_counts_wrong_identities_and_abstentions():
    rows = [(0.9, "same"), (0.9, "different"), (0.5, "same"), (0.1, "same"), (0.1, "different")]
    t = loop.tally(rows, accept=0.8, reject=0.2)
    assert (t["correct"], t["wrong"], t["abstained"]) == (2, 2, 1)
    assert (t["false_same"], t["false_different"]) == (1, 1)
    assert t["false_same_rate_of_different"] == 0.5


def test_refit_moves_the_accept_threshold_above_lookalike_strangers():
    # Strangers reach 0.6 on this site, so the shipped accept of 0.4 calls them the same person.
    rows = [(s, "different") for s in (0.42, 0.5, 0.55, 0.6)] + [(s, "same") for s in (0.7, 0.75, 0.8)]
    before = loop.tally(rows, 0.4, 0.35)
    acc, rej = loop.fit_thresholds(rows)
    after = loop.tally(rows, acc, rej)
    assert before["false_same"] == 4
    assert 0.6 < acc <= 0.7 and after["wrong"] == 0


def test_fold_split_is_fixed_and_roughly_even():
    ids = [f"identity_pair:er-{i:04d}" for i in range(400)]
    folds = [loop.fold_of(i) for i in ids]
    assert folds == [loop.fold_of(i) for i in ids]
    assert 150 < sum(folds) < 250


def test_sample_takes_each_stratum_and_never_pairs_two_places_at_once():
    rng = np.random.default_rng(0)
    docs = []
    for i in range(60):
        cam = f"C{i % 4}"
        docs.append({"tracklet_id": f"{cam}:{i // 8}:{i}", "camera_id": cam, "local_track_id": i // 8, "start_ts": float(i * 10),
                     "end_ts": float(i * 10 + 5), "global_id": f"P{i % 7}"})
    x = rng.normal(size=(60, 16))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    pairs = loop.sample_pairs(docs, x @ x.T, random.Random(0), n_cont=5, n_linked=5, n_by_sim=12,
                              quantiles=(0.5, 0.9, 1.0), overlap_groups=[])
    strata = [s for _, _, s in pairs]
    assert strata.count("same_track_continuation") == 5 and strata.count("module2_linked_cross_camera") == 5
    assert len({(i, j) for i, j, _ in pairs}) == len(pairs)
    for i, j, s in pairs:
        if s.startswith("similarity"):
            a, b = docs[i], docs[j]
            assert a["camera_id"] != b["camera_id"]
            assert not (min(a["end_ts"], b["end_ts"]) > max(a["start_ts"], b["start_ts"]))


def test_the_result_carries_tables_for_the_results_page():
    side = {"pairs": 10, "wrong": 2, "abstained": 1, "wrong_identity_rate": 0.2, "wrong_identity_ci95": [0.05, 0.5], "abstention_rate": 0.1}
    result = {"study_id": "s1", "release_id": "r1", "measured_at": "now", "reviewed_labels": {"same": 4, "different": 6, "not_a_person": 2},
              "not_sure": 3, "pending": 0, "pooled_held_out": {"before": side, "after": {**side, "wrong": 0, "wrong_identity_rate": 0.0}},
              "module2_person_ids": {"pairs_linked": 3, "linked_but_reviewer_says_different": 1, "pairs_not_linked": 7, "not_linked_but_reviewer_says_same": 2},
              "notes": ["n"]}
    out = loop.with_tables(result)
    assert out["title"] and out["source"].startswith("scripts/p4_site_a_loop.py") and out["notes"] == ["n"]
    for t in out["tables"]:
        assert all(len(r) == len(t["columns"]) for r in t["rows"])
    assert out["tables"][0]["rows"][1][2] == 0
    # "Not sure" is reported as its own answer, apart from pairs nobody has answered.
    assert ["not sure", 3] in out["tables"][1]["rows"] and ["not answered yet", 0] in out["tables"][1]["rows"]
