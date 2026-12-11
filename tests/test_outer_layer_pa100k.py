"""The partial gold scoring of scripts/annotation/kaggle_outer_layer_pa100k.py."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("outer", Path(__file__).resolve().parents[1] / "scripts" / "annotation" / "kaggle_outer_layer_pa100k.py")
outer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(outer)


def test_scores_long_garments_against_long_coat_gold():
    rows = [
        ("coat", "accept", True),      # right, accepted
        ("abaya", "reject", True),     # right, rejected
        ("none", "accept", True),      # wrong and wrongly accepted
        ("unsure", "unsure", True),
        ("jacket", "accept", False),   # a short jacket is allowed without a long coat
        ("coat", "accept", False),     # wrong and wrongly accepted
        ("none", "accept", False),
    ]
    s = outer.score(rows)
    assert s["long_coat_images"] == 4 and s["other_images"] == 3
    assert s["long_coat_proposed_long_garment"]["k"] == 2
    assert s["long_coat_proposed_none"]["k"] == 1
    assert s["other_proposed_long_garment"]["k"] == 1
    assert s["second_model_false_accept"] == {"k": 2, "n": 2, "rate": 1.0, "ci95": s["second_model_false_accept"]["ci95"]}
    assert s["second_model_true_accept"]["k"] == 1 and s["second_model_true_accept"]["n"] == 2
