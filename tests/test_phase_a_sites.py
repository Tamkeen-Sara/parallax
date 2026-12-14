"""The two Phase A site files load, are public data, and name only registered components."""

from __future__ import annotations

from pathlib import Path

from parallax.core.config import load_settings
from parallax.core.licences import load_register

ROOT = Path(__file__).resolve().parents[1]


def test_site_a_skeleton_loads_as_public_meva_data():
    s = load_settings(ROOT / "configs/sites/meva_a.yaml")
    assert s.site == "meva_a" and s.data_class == "public"
    assert s.perception.detector == "rfdetr" and s.perception.pose == "rtmpose"
    assert s.agent.provider == "openai_compatible", "the local reasoning model is the default on site A"
    assert s.store.url.startswith("postgresql://"), "site A runs on PostgreSQL with pgvector (S1)"


def test_site_b_is_chirla():
    s = load_settings(ROOT / "configs/sites/chirla.yaml")
    assert s.site == "chirla_b" and s.data_class == "public"
    assert {c.site for c in s.cameras} == {"chirla_b"}
    # S1: no stand-in on site B. The ground truth boxes score the identity suite but do not feed
    # the live pipeline, and the agent is the local reasoning model as on site A.
    assert s.perception.detector == "rfdetr" and s.perception.pose == "rtmpose"
    assert not s.allow_standins
    assert s.agent.provider == "openai_compatible"


def test_phase_a_datasets_and_models_are_in_the_licence_register():
    ids = set(load_register(ROOT / "docs/LICENCES.md"))
    for needed in ("meva", "mevid", "grew", "lfw", "pa100k", "chirla", "market1501", "celeb_reid", "rstpreid", "avenue", "le2i",
                   "yunet", "sface", "insightface", "rethinking-par", "c7-video-anomaly", "c8-fall", "vllm", "alembic", "psycopg"):
        assert needed in ids, needed


def test_site_a_selection_meets_the_phase_a_rules():
    """The committed selection: 8 to 12 cameras, indoor and outdoor views, an overlapping pair, a
    chain of at least three views that do not overlap, March clips that carry labels and GPS."""
    import json

    sel = json.loads((ROOT / "configs/meva/site_a_selection.json").read_text())
    cams = {c["camera"] for c in sel["clips"]}
    assert 8 <= len(cams) <= 12
    first = sel["windows"][0]
    assert first["indoor"] and first["outdoor"]
    assert first["overlapping_sets"], "at least one pair of overlapping views"
    sets = {c: s for c, s in first["camera_sets"].items()}
    distinct = len({s for s in sets.values() if s}) + sum(1 for s in sets.values() if not s)
    assert distinct >= 3, "a chain of views that do not overlap"
    assert all(c["date"].startswith("2018-03") for c in sel["clips"]), "labels and GPS exist for March only"
    assert {c["slot"] for c in sel["clips"]} <= set(sel["gps_slots"])
    assert "CC BY 4.0" in sel["licence"] and sel["selection_seed"] == 0
    assert sel["total_bytes"] == sum(c["bytes"] for c in sel["clips"]) and sel["total_bytes"] > 0


def test_site_a_truth_files_and_site_file_agree_with_the_selection():
    import gzip
    import json

    sel = json.loads((ROOT / "configs/meva/site_a_selection.json").read_text())
    truth = ROOT / "configs/meva/site_a"
    cams = json.loads((truth / "cameras.json").read_text())
    assert {c["camera"] for c in cams} == {c["camera"] for c in sel["clips"]}
    for c in cams:
        if c["camera_model"]:
            assert (truth / c["camera_model"]).exists()
    acts = [json.loads(line) for line in (truth / "activities.jsonl").read_text().splitlines()]
    assert acts and {a["clip"] for a in acts} <= {c["name"] for c in sel["clips"]}
    with gzip.open(truth / "gps.jsonl.gz", "rt") as f:
        first = json.loads(f.readline())
    assert {"slot", "logger", "utc", "lat", "lon"} <= set(first)
    s = load_settings(ROOT / "configs/sites/meva_a.yaml")
    assert len(s.cameras) == len(sel["clips"]) and {c.site for c in s.cameras} == {"meva_a"}
    assert s.reid.overlap_groups, "overlapping views are declared"
    total = sum(p.stat().st_size for p in truth.rglob("*") if p.is_file())
    assert total < 5_000_000, "only small files go into the repository"


def test_site_a_replays_from_the_cache_and_proxies():
    """D2: the laptop plays the display proxies that the Kaggle cache run writes, one per clip, and
    each name maps back to the original video on Kaggle."""
    import json

    import yaml

    sel = json.loads((ROOT / "configs/meva/site_a_selection.json").read_text())
    s = load_settings(ROOT / "configs/sites/meva_a.yaml")
    assert s.perception.cache == "data/meva_a/cache/meva_a_cache.pkl"
    # Sources resolve to absolute paths once loaded; their endings name the proxies.
    got = sorted("/".join(Path(c.source).parts[-4:]) for c in s.cameras)
    assert got == sorted(f"data/meva_a/proxy/{c['name']}.r13.mp4" for c in sel["clips"])
    raw = yaml.safe_load((ROOT / "configs/sites/meva_a.yaml").read_text(encoding="utf-8"))
    assert all("fps" not in c for c in raw["cameras"]), "a proxy's frame rate comes from the proxy file"


def test_frame_sizes_come_from_the_cache():
    from parallax.pipelines.data.meva import apply_proxies

    text = "cameras:\n- camera_id: G1\n  source: data/meva_a/proxy/a.r13.mp4\n  start_time: '2018-03-07T11:00:00'\n" \
           "- camera_id: G2\n  source: data/meva_a/proxy/b.r13.mp4\n  frame_size: [1, 1]\n  start_time: '2018-03-07T11:00:00'\n" \
           "- camera_id: G3\n  source: data/meva_a/proxy/c.r13.mp4\n"
    proxies = {"a.r13": {"file": "a.r13.mp4", "frame_size": [1920, 1080]}, "b.r13": {"file": "b.r13.mp4", "frame_size": [1280, 720]}}
    out, missing = apply_proxies(text, proxies)
    assert missing == ["c.r13"]
    assert "frame_size: [1920, 1080]" in out and "frame_size: [1280, 720]" in out and "frame_size: [1, 1]" not in out
    assert apply_proxies(out, proxies)[0] == out, "running it twice changes nothing"
