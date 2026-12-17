"""Addendum item 3: the UG corridor occupancy report counts and buckets people, and never writes
inside the footage root (parallax.core.footage.FootageGuard)."""

import json
import sys
from pathlib import Path

import pytest
import yaml

from parallax.core.footage import FootageWriteRefused
from scripts.ug_occupancy_report import main


def _site(root: Path) -> str:
    vids = Path("data/demo/videos")
    if not (vids / "index.json").exists():
        from parallax.demo.synthetic import generate

        generate(vids)
    cfg = yaml.safe_load(Path("configs/sites/demo.yaml").read_text())
    cfg["cameras"] = cfg["cameras"][:1]  # one short synthetic clip is enough for a smoke test
    p = root / "site.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def test_report_counts_boxes_and_ranks_the_busiest_buckets(tmp_path, monkeypatch):
    site = _site(tmp_path)
    out = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["ug_occupancy_report.py", "--site", site, "--out", str(out),
                                       "--bucket-s", "2", "--log-every", "0"])
    assert main() == 0
    report = json.loads(out.read_text())
    assert report["frames"] > 0
    assert report["total_person_boxes"] >= 0
    assert report["seconds_to_run"] >= 0
    series = report["count_over_time"]
    assert all(s["count"] >= 0 for s in series)
    busiest = report["busiest_moments"]
    assert len(busiest) <= 10
    assert busiest == sorted(busiest, key=lambda r: -r["count"])
    assert all(b in series for b in busiest)
    grid = report["heatmap"]["grid"]
    counts = report["heatmap"]["counts"]
    assert len(counts) == grid[1] and all(len(row) == grid[0] for row in counts)
    assert sum(sum(row) for row in counts) == report["total_person_boxes"]


def test_report_refuses_an_output_path_inside_the_footage_root(tmp_path, monkeypatch):
    site = _site(tmp_path)
    monkeypatch.setattr(sys, "argv", ["ug_occupancy_report.py", "--site", site,
                                       "--out", "data/demo/videos/report.json"])
    with pytest.raises(FootageWriteRefused):
        main()
