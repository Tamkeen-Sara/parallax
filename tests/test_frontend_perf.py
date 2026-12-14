"""The U2a checks of scripts/frontend_perf.py, on measured rows without a browser."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("frontend_perf", Path(__file__).resolve().parents[1] / "scripts" / "frontend_perf.py")
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)


def test_a_3d_chunk_before_first_paint_fails():
    assert fp.verdict({"fcp_ms": 400, "three_requested_ms": 120, "three_expected": True}) == ["the 3D chunk was requested before the first paint"]
    assert fp.verdict({"fcp_ms": 400, "three_requested_ms": 650, "three_expected": True, "fps": 58}) == []


def test_a_plain_page_must_not_fetch_the_3d_chunk():
    assert "a page without a 3D scene downloaded the 3D chunk" in fp.verdict({"fcp_ms": 300, "three_requested_ms": 900, "three_expected": False})


def test_slow_frames_fail_only_when_drawn_on_a_gpu():
    assert fp.verdict({"fps": 31.0, "software_webgl": False}) == ["31 frames per second, below 50"]
    assert fp.verdict({"fps": 9.0, "software_webgl": True}) == []
    assert fp.software_renderer("ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)))")
    assert not fp.software_renderer("ANGLE (Intel, Intel(R) UHD Graphics 620 Direct3D11)")
