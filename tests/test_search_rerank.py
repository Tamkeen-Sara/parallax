"""The vision second look re-orders the best search results and never hides a failure."""

from __future__ import annotations

import numpy as np
import pytest

from parallax.modules.search import rerank as rr
from parallax.modules.search.rerank import RerankError, VlmReranker, parse_answer


def test_parse_answer_reads_the_verdict_word_and_the_reason():
    assert parse_answer("Yes, red shirt and black trousers") == ("yes", "red shirt and black trousers")
    assert parse_answer("**No** the person wears blue")[0] == "no"
    assert parse_answer("Unsure. Too far away.")[0] == "unsure"
    assert parse_answer("The image shows a courtyard")[0] == "unsure"


def rows():
    return [
        {"tracklet_id": f"t{i}", "score": s, "thumb_ref": f"thumbs/{i}.jpg", "matched": []}
        for i, s in enumerate([0.9, 0.8, 0.7, 0.6])
    ]


def test_the_vision_answer_changes_the_order_of_the_checked_rows(monkeypatch):
    answers = {"t0": "no", "t1": "yes", "t2": "yes"}
    r = VlmReranker("http://localhost:8081/v1", "qwen3-vl-2b", "campus", ("localhost",))
    monkeypatch.setattr(r, "ask", lambda q, crop: (answers[crop["id"]], "because"))
    out = r.rerank("red shirt", rows(), lambda row: {"id": row["tracklet_id"]} if row["tracklet_id"] != "t3" else None, top=3)
    assert [x["tracklet_id"] for x in out[:3]] == ["t1", "t2", "t0"]
    assert out[0]["vlm"]["verdict"] == "yes" and out[0]["first_stage_score"] == 0.8
    assert out[2]["score"] == pytest.approx(0.45)


def test_rows_beyond_top_and_rows_without_a_thumbnail_are_kept_and_marked():
    r = VlmReranker("http://localhost:8081/v1", "qwen3-vl-2b", "campus", ("localhost",))
    r.ask = lambda q, crop: ("yes", "")  # type: ignore[method-assign]
    out = r.rerank("x", rows(), lambda row: None, top=2)
    assert [x["tracklet_id"] for x in out] == ["t0", "t1", "t2", "t3"]
    assert out[0]["vlm"]["verdict"] == "not_checked" and "vlm" not in out[3]


def test_a_campus_site_refuses_a_model_host_outside_the_lab():
    with pytest.raises(Exception, match="(?i)lab|campus|refus"):
        VlmReranker("https://api.example.com/v1", "m", "campus", ())


def test_an_unreachable_model_raises_a_rerank_error(monkeypatch):
    import httpx

    def boom(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "post", boom)
    r = VlmReranker("http://localhost:9/v1", "m", "campus", ("localhost",))
    with pytest.raises(RerankError):
        r.ask("x", np.zeros((64, 32, 3), np.uint8))


def test_module_constants_are_consistent():
    assert set(rr.SCORE) == {"yes", "no", "unsure"}
