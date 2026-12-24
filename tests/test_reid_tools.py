"""The orchestrator tools Module 2 exposes (parallax/modules/reid/module.py). A claim that lists
several sightings used to pack them into one run-on sentence; it now also carries the sightings
as structured detail, so the evidence board can draw a timeline instead."""

from __future__ import annotations

from parallax.core.config import Settings
from parallax.core.context import Context
from parallax.modules.reid.module import ReIDModule


def ctx_for(tmp_path):
    s = Settings(site="t", data_class="public", strict_models=False,
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    return Context.from_settings(s)


def module_for(ctx):
    m = ReIDModule()
    m.load(ctx)
    return m


def put(ctx, tid, gid, cam, a, b):
    doc = {"tracklet_id": tid, "global_id": gid, "camera_id": cam, "start_ts": a, "end_ts": b, "verdict": "known"}
    ctx.store.put("tracklet", tid, doc, camera_id=cam, ts=a, global_id=gid, status="known")


def test_where_else_attaches_the_sightings_as_detail_not_only_as_prose(tmp_path):
    ctx = ctx_for(tmp_path)
    put(ctx, "t1", "P1", "cr01", 0, 10)
    put(ctx, "t2", "P1", "cr02", 40, 50)
    m = module_for(ctx)

    out = m.tool_where_else("P1")
    [claim] = out["claims"]
    assert claim["detail"]["sightings"] == [
        {"tracklet_id": "t1", "camera_id": "cr01", "start_ts": 0, "end_ts": 10},
        {"tracklet_id": "t2", "camera_id": "cr02", "start_ts": 40, "end_ts": 50},
    ]
    # The sentence is a short headline; the timeline in detail carries the per-sighting specifics.
    assert claim["text"].startswith("P1 was seen 2 times across 2 cameras, ")
    assert claim["text"].endswith("See the timeline below.")
    assert out["result"]["sightings"] == claim["detail"]["sightings"]


def test_where_else_with_no_sightings_has_no_detail(tmp_path):
    ctx = ctx_for(tmp_path)
    m = module_for(ctx)
    out = m.tool_where_else("P9")
    [claim] = out["claims"]
    assert claim["text"] == "No sightings of P9 in the requested range."
    assert "detail" not in claim


def test_a_trajectory_names_the_cameras_in_the_order_they_were_visited(tmp_path):
    ctx = ctx_for(tmp_path)
    put(ctx, "t1", "P1", "cr03", 0, 30)
    put(ctx, "t2", "P1", "cr03", 40, 60)
    put(ctx, "t3", "P1", "ug01", 300, 320)
    put(ctx, "t4", "P1", "cr01", 400, 900)
    m = module_for(ctx)
    out = m.tool_where_else("P1")
    assert [v["camera_id"] for v in out["result"]["route"]] == ["cr03", "ug01", "cr01"]
    text = out["claims"][0]["text"]
    assert text.index("cr03 (") < text.index("ug01 (") < text.index("cr01 (")


def test_a_name_that_is_not_a_timetable_teacher_finds_nobody(tmp_path):
    ctx = ctx_for(tmp_path)
    m = module_for(ctx)
    out = m.tool_where_else("Someone Else")
    assert out["result"]["error"] and "detail" not in out["claims"][0]
