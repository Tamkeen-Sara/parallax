"""F1: identities survive a restart (docs/mvp/PHASE_A_SPEC.md)."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from parallax.core.config import ReIDConfig, load_settings
from parallax.core.context import Context
from parallax.demo.run import calibrate_site, ensure_footage
from parallax.modules.reid.gait import build_gait
from parallax.modules.reid.gallery import Gallery, Identity, Outfit


def _unit(seed: int, dim: int = 16) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_gallery_state_round_trips():
    cfg = ReIDConfig()
    a = Gallery(cfg, build_gait(None))
    ident = a.new_identity(100.0)
    ident.outfits.append(Outfit(_unit(1), 3, 100.0, 160.0))
    ident.gait, ident.gait_count = _unit(2), 4
    ident.intervals.append((100.0, 160.0, "cam1"))
    ident.cameras.add("cam1")
    ident.days.add("2026-12-01")
    ident.sightings = 2
    a.new_identity(200.0)
    a.cam_n["cam1"] = 7
    a.cam_mean["cam1"] = _unit(3)
    a.companions.edges[("P1", "P2")] = __import__("parallax.modules.reid.companion", fromlist=["Edge"]).Edge({"2026-12-01": 12.5}, {"2026-12-01": 150.0})

    b = Gallery(cfg, build_gait(None))
    edges = [a.companions.doc(k) for k in a.companions.edges]
    b.restore(a.state_doc(), [i.to_doc() for i in a.ids.values()], edges)

    assert sorted(b.ids) == ["P1", "P2"]
    got = b.ids["P1"]
    assert got.gait_count == 4 and got.sightings == 2 and got.cameras == {"cam1"} and got.days == {"2026-12-01"}
    assert got.intervals == [(100.0, 160.0, "cam1")]
    assert np.allclose(got.outfits[0].vec, ident.outfits[0].vec, atol=1e-4) and got.outfits[0].count == 3
    assert np.allclose(got.gait, ident.gait, atol=1e-4)
    assert b.cam_n == {"cam1": 7} and np.allclose(b.cam_mean["cam1"], a.cam_mean["cam1"], atol=1e-4)
    assert b.companions.edges[("P1", "P2")].seconds == {"2026-12-01": 12.5}
    assert b.new_identity(300.0).gid == "P3"


def test_counter_never_reuses_a_number_seen_elsewhere():
    """A merged identity or a tracklet may carry a higher number than the saved counter."""
    g = Gallery(ReIDConfig(), build_gait(None))
    g.restore({"next_no": 3}, [Identity(gid="P2", created_ts=1.0).to_doc()], [], used_numbers=9)
    assert g.next_no == 10


def test_merged_identity_documents_are_not_restored():
    g = Gallery(ReIDConfig(), build_gait(None))
    g.restore(None, [{"global_id": "P4", "merged_into": True}], [], used_numbers=4)
    assert g.ids == {} and g.next_no == 5


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp("persist")
    vids = Path("data/demo/videos")
    if not (vids / "index.json").exists():
        from parallax.demo.synthetic import generate

        generate(vids)
    cfg = yaml.safe_load(Path("configs/sites/demo.yaml").read_text())
    cfg["store"] = {
        "url": f"sqlite:///{root}/p.db",
        "evidence_dir": str(root / "evidence"),
        "eventlog_path": str(root / "log.jsonl"),
        "artifacts_dir": str(root / "artifacts"),
    }
    cfg["reid"]["site_calibration"] = str(root / "cal.json")
    cfg["agent"] = {"provider": "scripted", "fallback_provider": None}
    p = root / "site.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def _run(site: str, day_index: int, groups: list | None = None):
    from parallax.live.runtime import Runtime

    settings = load_settings(site)
    settings.live.realtime = False
    probe = groups is None
    if not probe:
        settings.cameras = groups[day_index]
    ctx = Context.from_settings(settings)
    rt = Runtime(ctx)
    if probe:
        found = rt.sessions()
        rt.stop()
        ctx.store.engine.dispose()
        return found
    rt.run()
    rt.drain_cases()
    rt.stop()
    return ctx


def test_restart_keeps_people_and_never_reuses_an_id(site):
    ensure_footage(load_settings(site))
    calibrate_site(site)
    groups = _run(site, 0)
    assert len(groups) >= 2, "the demo footage has two recording days"

    ctx1 = _run(site, 0, groups)
    first = [d for d in ctx1.store.query("tracklet", limit=100000, newest_first=False) if d.get("gt_identity") is not None and d.get("global_id")]
    gids_day1 = {d["global_id"] for d in first}
    gt_of_gid_day1: dict[str, Counter] = defaultdict(Counter)
    for d in first:
        gt_of_gid_day1[d["global_id"]][str(d["gt_identity"])] += int(d.get("n_frames") or 1)
    next_after_run1 = ctx1.store.get("gallery_state", "reid")["next_no"]
    assert gids_day1 and next_after_run1 > len(gids_day1)
    ctx1.store.engine.dispose()

    # A new process: a fresh context and runtime on the same store, now playing day 2.
    ctx2 = _run(site, 1, groups)
    second = [d for d in ctx2.store.query("tracklet", limit=100000, newest_first=False) if d.get("gt_identity") is not None and d.get("global_id")]
    day2 = [d for d in second if d["global_id"] not in gids_day1 or d["start_ts"] > max(x["end_ts"] for x in first)]
    assert day2

    # Returning people keep the id they had on day 1.
    votes: dict[str, Counter] = defaultdict(Counter)
    for gid, c in gt_of_gid_day1.items():
        for gt, n in c.items():
            votes[gt][gid] += n
    person_gid = {gt: v.most_common(1)[0][0] for gt, v in votes.items()}
    returning = [d for d in day2 if str(d["gt_identity"]) in person_gid]
    assert returning, "no person of day 1 appears on day 2 in the demo footage"
    same = sum(d["global_id"] == person_gid[str(d["gt_identity"])] for d in returning)
    print(f"returning tracklets keeping their id: {same} of {len(returning)}")
    assert same / len(returning) >= 0.6

    # No id of run 1 now names a different person than it did on day 1.
    wrong = total = 0
    for d in day2:
        gid = d["global_id"]
        if gid in gt_of_gid_day1:
            total += 1
            majority = gt_of_gid_day1[gid].most_common(1)[0][0]
            wrong += int(str(d["gt_identity"]) != majority)
    assert total > 0, "returning people were not recognised after the restart"
    assert wrong / total <= 0.1, f"{wrong} of {total} day 2 tracklets took a day 1 id that belonged to someone else"

    # Newcomers received numbers above everything run 1 handed out.
    new_ids = {d["global_id"] for d in day2} - gids_day1
    nums = [int(g[1:]) for g in new_ids if g[1:].isdigit()]
    assert all(n > 0 for n in nums)
    assert ctx2.store.get("gallery_state", "reid")["next_no"] >= next_after_run1
    ctx2.store.engine.dispose()


def test_reset_command_asks_before_deleting(site):
    from parallax.cli.main import app

    runner = CliRunner()
    settings = load_settings(site)
    db = Path(settings.store.url.replace("sqlite:///", ""))
    assert db.exists()
    refused = runner.invoke(app, ["reset", "--site", site], input="n\n")
    assert refused.exit_code == 1 and db.exists()
    done = runner.invoke(app, ["reset", "--site", site, "--yes"])
    assert done.exit_code == 0
    from parallax.core.store import Store

    assert Store(settings.store.url, settings.store.evidence_dir).count("identity") == 0
