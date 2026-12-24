"""Search reads a query with the local reasoning model and matches the things it names against the
vision model's stored descriptions of each tracklet. Both models are replaced here by fixed
answers, so these tests run offline; the word rules stay the fallback when the model is off."""
from __future__ import annotations

import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from parallax.modules.search import captions, understand  # noqa: E402
from parallax.modules.search.module import clean_things  # noqa: E402
from tests.test_search_sex_is_advisory import module  # noqa: E402,F401


def _reading(monkeypatch, sex=None, things=()):
    def fake(query, *a, **k):
        return {"sex": sex, "upper": [], "lower": [], "any": [], "garments": [], "things": [list(t) for t in things], "actions": []}

    monkeypatch.setattr(understand, "read_query", fake)


def test_the_model_decides_the_sex_a_query_asks_for_without_a_word_list(module, monkeypatch):  # noqa: F811
    # "aunty" is in no word list: the word rules see no sex and keep both people.
    assert {r["tracklet_id"] for r in module.search("an aunty")["results"]} == {"cam01:high", "cam01:low"}
    module.ctx.settings.search.understand_query = True
    _reading(monkeypatch, sex="female")
    out = module.search("an aunty")
    assert [r["tracklet_id"] for r in out["results"]] == ["cam01:high"]
    assert out["understanding"]["sex"] == "female"
    # "a person" asks for both, even though the model is asked.
    _reading(monkeypatch, sex=None)
    assert {r["tracklet_id"] for r in module.search("a person")["results"]} == {"cam01:high", "cam01:low"}


def test_a_thing_the_attribute_models_do_not_know_is_found_from_the_description(module, monkeypatch):  # noqa: F811
    store = module.ctx.store
    low = store.get("tracklet", "cam01:low")
    store.put(captions.KIND, "cam01:low", {"tracklet_id": "cam01:low", "camera_id": "cam01", "ts": low["start_ts"],
                                           "caption": "A man in a white kurta walking while holding a cat.", "holding": ["cat"], "carrying": []},
              camera_id="cam01", ts=low["start_ts"])
    high = store.get("tracklet", "cam01:high")
    store.put(captions.KIND, "cam01:high", {"tracklet_id": "cam01:high", "camera_id": "cam01", "ts": high["start_ts"],
                                            "caption": "A woman sitting at a desk writing.", "holding": ["pen"], "carrying": []},
              camera_id="cam01", ts=high["start_ts"])
    module.ctx.settings.search.understand_query = True
    _reading(monkeypatch, things=[["cat", "kitten"]])
    out = module.search("a person holding a cat")
    assert out["results"][0]["tracklet_id"] == "cam01:low"
    assert "described: cat" in out["results"][0]["matched"]
    assert out["results"][0]["caption"].endswith("holding a cat.")
    assert out["captions"] == {"used": True, "described": 2, "of": 2}


def test_without_an_answer_from_the_model_the_word_rules_are_used_and_said(module, monkeypatch):  # noqa: F811
    module.ctx.settings.search.understand_query = True

    def down(*a, **k):
        raise understand.UnderstandError("no answer")

    monkeypatch.setattr(understand, "read_query", down)
    out = module.search("a man")
    assert out["understanding"]["by"] == "word rules" and [r["tracklet_id"] for r in out["results"]] == ["cam01:low"]
    assert module.ctx.log.records(kind="search_understand_failed")


def test_descriptions_and_readings_are_parsed_strictly():
    cap = captions.parse_caption('<think>x</think>{"caption": "A man holding cats.", "holding": ["a hand", "Cats"], "carrying": "the bag"}')
    assert cap == {"caption": "A man holding cats.", "holding": ["cats"], "carrying": ["bag"]}
    assert captions.match(cap, [["cat", "kitten"]]) == (1.0, ["cat"])
    assert captions.match(cap, [["umbrella"]]) == (0.0, [])
    assert captions.match(None, [["cat"]]) == (None, [])
    with pytest.raises(captions.CaptionError):
        captions.parse_caption("no json here")
    r = understand.parse_reading('{"sex": "any", "things": [["cat", "kitten"], "box"], "upper_colours": ["white"]}')
    assert r["sex"] is None and r["things"] == [["cat", "kitten"], ["box"]] and r["upper"] == ["white"]
    assert clean_things([["students", "pupils"], ["cat", "kitten"], ["sitting"], ["['walking']"]]) == [["cat", "kitten"]]
