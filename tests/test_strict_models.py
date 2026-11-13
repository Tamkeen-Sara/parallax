"""Strict real-models mode: a stand-in never runs silently on a real site."""

from __future__ import annotations

import pytest

from parallax.core.config import Settings
from parallax.core.strict import StrictModelsError, check_models, find_standins, strict_enabled


def settings(**kw) -> Settings:
    base = {"site": "campus_real", "perception": {"detector": "rfdetr", "pose": "none"}, "agent": {"provider": "openai_compatible"}}
    base.update(kw)
    return Settings(**base)


class FakeCtx:
    """Only the bundle lookup the check needs."""

    def __init__(self, bundles: set[tuple[str, str]]):
        self.bundles = bundles

    def bundle_dir(self, module: str, component: str):
        return "dir" if (module, component) in self.bundles else None


REAL = FakeCtx({("reid", "appearance"), ("reid", "gait")})


def test_the_synthetic_demo_is_not_strict_and_a_real_site_is():
    assert not strict_enabled(Settings(site="demo-synthetic"))
    assert strict_enabled(Settings(site="campus_real"))
    assert strict_enabled(Settings(site="demo-synthetic", strict_models=True))
    assert not strict_enabled(Settings(site="campus_real", strict_models=False))


def test_a_real_site_with_real_models_passes():
    assert check_models(settings(), REAL) == []


def test_a_missing_stand_in_stops_the_run_and_says_how_to_fix_it():
    with pytest.raises(StrictModelsError) as e:
        check_models(settings(perception={"detector": "motion", "pose": "none"}), REAL)
    assert "detector:motion" in str(e.value) and "rfdetr" in str(e.value)


def test_an_unregistered_gait_bundle_is_reported():
    keys = [s.key for s in find_standins(settings(), FakeCtx({("reid", "appearance")}))]
    assert keys == ["gait:heuristic"]


def test_the_scripted_planner_is_a_stand_in_on_a_real_site():
    keys = [s.key for s in find_standins(settings(agent={"provider": "scripted"}), REAL)]
    assert keys == ["agent:scripted"]


def test_an_allowed_stand_in_runs_and_is_returned_so_it_can_be_reported():
    s = settings(perception={"detector": "sidecar", "pose": "sidecar"}, allow_standins=["detector:sidecar", "pose:sidecar"])
    assert [x.key for x in check_models(s, REAL)] == ["detector:sidecar", "pose:sidecar"]


def test_allowing_one_stand_in_does_not_allow_another():
    s = settings(perception={"detector": "sidecar", "pose": "sidecar"}, allow_standins=["detector:sidecar"])
    with pytest.raises(StrictModelsError, match="pose:sidecar"):
        check_models(s, REAL)


def test_a_cached_replay_does_not_need_an_appearance_bundle():
    s = settings(perception={"detector": "rfdetr", "pose": "none", "cache": "x.pkl"})
    assert "appearance:histogram" not in [x.key for x in find_standins(s, FakeCtx({("reid", "gait")}))]


def test_lax_mode_returns_the_stand_ins_without_raising():
    s = settings(strict_models=False, perception={"detector": "motion", "pose": "none"})
    assert [x.key for x in check_models(s, REAL)] == ["detector:motion"]
