"""End to end: synthetic two-day, three-camera footage through every tier, evaluation and replay."""

from pathlib import Path

import pytest
import yaml

from parallax.demo.run import calibrate_site, run_demo


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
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


def test_full_demo(site):
    cal = calibrate_site(site)
    assert cal["tau_reject"] <= cal["tau_accept"]
    res = run_demo(site)
    assert res["log"]["ok"]
    assert sum(res["metrics"]["frames"].values()) > 3000
    kinds = {e["kind"] for e in res["events"]}
    assert {"fall", "abandoned_object"} <= kinds
    assert all(r["ok"] for r in res["replays"])
    by = {r["suite"]: r for r in res["eval"]["results"]}
    mtmc = by["mtmc-identity-demo"]["metrics"]
    assert mtmc["idf1"] >= 0.7
    assert mtmc["wrong_id_rate"] <= 0.05
    # The demo runs the scripted planner, whose cases are never results (rule 6), so the
    # orchestrator suite says so instead of scoring them.
    orch = by["orchestrator-soundness"]
    assert orch["status"] == "skipped" and "scripted planner" in orch["reason"]
