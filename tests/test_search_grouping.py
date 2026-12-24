"""Search results grouped so one person is one row, and the vision model's sex check.

The vision model is a stand-in that returns a fixed answer; it tests how answers are used, not
how well the real model answers.
"""

from types import SimpleNamespace

import numpy as np

from parallax.modules.search.grouping import group_results
from parallax.modules.search.sex import parse_sex, person_female, query_sex, sex_gate


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def row(tid, gid, cam, ts, score, end=None):
    return {"tracklet_id": tid, "global_id": gid, "camera_id": cam, "ts": ts, "end_ts": end if end is not None else ts + 8, "score": score}


A, B = unit([1, 0, 0, 0]), unit([0, 1, 0, 0])


def test_unidentified_lookalikes_close_in_time_join_the_identified_row():
    vecs = {"t1": A, "t2": unit([1, 0.05, 0, 0]), "t3": unit([1, 0.04, 0, 0]), "t4": B, "t5": unit([1, 0.05, 0, 0])}
    results = [
        row("t2", None, "cr01", 100, 0.9),   # unidentified, ranked first
        row("t1", "P52", "cr01", 130, 0.8),
        row("t3", None, "cr01", 150, 0.7),
        row("t4", None, "cr01", 140, 0.6),   # same camera and time, different look
        row("t5", None, "cr01", 2000, 0.5),  # same look, half an hour later
    ]
    rows = group_results(results, vecs.get, window_s=120, min_similarity=0.95)
    assert [r["tracklet_id"] for r in rows] == ["t1", "t4", "t5"]
    p52 = rows[0]
    assert p52["global_id"] == "P52" and p52["score"] == 0.9 and set(p52["members"]) == {"t1", "t2", "t3"}
    assert {s["grouped_by"] for s in p52["other_sightings"]} == {"similar look, same camera"}


def test_unidentified_tracklets_group_among_themselves_but_not_across_cameras():
    vecs = {"a": A, "b": unit([1, 0.02, 0, 0]), "c": unit([1, 0.02, 0, 0])}
    results = [row("a", None, "cr01", 0, 0.9), row("b", None, "cr01", 20, 0.8), row("c", None, "cr03", 20, 0.7)]
    rows = group_results(results, vecs.get, 120, 0.95)
    assert [r["members"] for r in rows] == [["a", "b"], ["c"]]


def test_same_person_id_is_one_row_and_a_missing_vector_stands_alone():
    results = [row("x1", "P1", "cr01", 0, 0.9), row("x2", "P1", "cr05", 5000, 0.4), row("y", None, "cr01", 10, 0.3)]
    rows = group_results(results, lambda t: None, 120, 0.9)
    assert [r["members"] for r in rows] == [["x1", "x2"], ["y"]]
    assert rows[0]["other_sightings"][0]["grouped_by"] == "person id"


def test_query_sex_words():
    assert query_sex("a woman in white") == "female"
    assert query_sex("A man in black") == "male"
    assert query_sex("girls near the door") == "female"
    assert query_sex("a man and a woman") is None
    assert query_sex("someone in a white shirt") is None
    assert query_sex("manager in a blue shirt") is None


def test_the_sex_gate_drops_only_clear_cases():
    assert sex_gate(0.1, "female", 0.5, 0.3) == "drop"
    assert sex_gate(0.3, "female", 0.5, 0.3) == "keep"
    assert sex_gate(0.85, "male", 0.5, 0.3) == "drop"
    assert sex_gate(0.7, "male", 0.5, 0.3) == "keep"
    assert sex_gate(None, "male", 0.5, 0.3) == "unknown"
    docs = [{"attributes": {"pedestrian": {"Female": 0.2}}}, {"attributes": {"pedestrian": {"Female": 0.4}}}, {"attributes": {}}]
    assert abs(person_female(docs) - 0.3) < 1e-9 and person_female([{}]) is None


def test_parse_sex():
    assert parse_sex("Woman.") == "female" and parse_sex("man") == "male" and parse_sex("<think>x</think> unsure") == "unsure"
    assert parse_sex("I cannot tell") == "unsure"


def test_the_vision_model_drops_the_other_sex_among_the_best_rows(tmp_path, monkeypatch):
    import cv2

    from parallax.modules.search import module as search_module
    from parallax.modules.search.module import SearchModule

    store = SimpleNamespace(evidence_path=lambda ref: tmp_path / ref)
    # Each image carries its own grey level, so the stand-in answers by image and not by call order.
    for level, name in enumerate("abc"):
        cv2.imwrite(str(tmp_path / f"{name}.png"), np.full((40, 20, 3), 50 * (level + 1), np.uint8))
    answers = {50: "female", 100: "male", 150: "unsure"}

    class StandIn:
        def __init__(self, *a, **k):
            pass

        def ask(self, img):
            return answers[int(img[0, 0, 0])]

    monkeypatch.setattr(search_module, "SexCheck", StandIn)
    m = SearchModule()
    logs = []
    m.ctx = SimpleNamespace(store=store, log=SimpleNamespace(append=lambda *a: logs.append(a)),
                            settings=SimpleNamespace(agent=SimpleNamespace(vlm_base_url="http://localhost:8081/v1", vlm_model="stand-in", lab_hosts=[]),
                                                     data_class="campus", search=SimpleNamespace(sex_vlm_top=10)))
    rows = [{"tracklet_id": n, "thumb_ref": f"{n}.png", "score": 1.0} for n in "abc"]
    info = {}
    kept = m._sex_vlm(rows, "female", info)
    assert [r["tracklet_id"] for r in kept] == ["a", "c"]
    assert info["vlm"] == "done" and info["vlm_dropped"] == 1 and info["vlm_checked"] == 3


def test_the_vision_model_keeps_asking_until_a_full_page_of_the_right_sex_survives(tmp_path, monkeypatch):
    import cv2

    from parallax.modules.search import module as search_module
    from parallax.modules.search.module import SearchModule

    # Twelve rows, best first: the first eight are men and the last four are women. With a page
    # of three, the check must reach past the first batch of men to fill the page with women.
    for i in range(12):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((40, 20, 3), 10 * (i + 1), np.uint8))

    class StandIn:
        def __init__(self, *a, **k):
            pass

        def ask(self, img):
            return "male" if int(img[0, 0, 0]) <= 80 else "female"

    monkeypatch.setattr(search_module, "SexCheck", StandIn)
    m = SearchModule()
    m.ctx = SimpleNamespace(store=SimpleNamespace(evidence_path=lambda ref: tmp_path / ref), log=SimpleNamespace(append=lambda *a: None),
                            settings=SimpleNamespace(agent=SimpleNamespace(vlm_base_url="http://localhost:8081/v1", vlm_model="stand-in", lab_hosts=[]),
                                                     data_class="campus", search=SimpleNamespace(sex_vlm_top=40)))
    rows = [{"tracklet_id": str(i), "thumb_ref": f"{i}.png", "score": 1.0 - i / 100} for i in range(12)]
    info = {}
    kept = m._sex_vlm(rows, "female", info, k=3)
    assert [r["tracklet_id"] for r in kept] == ["8", "9", "10"]
    assert info["vlm_dropped"] == 8 and info["vlm_checked"] == 12
