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
    assert s.store.url.endswith("runs/meva_a/parallax.db")


def test_site_b_is_chirla():
    s = load_settings(ROOT / "configs/sites/chirla.yaml")
    assert s.site == "chirla_b" and s.data_class == "public"
    assert {c.site for c in s.cameras} == {"chirla_b"}


def test_phase_a_datasets_and_models_are_in_the_licence_register():
    ids = set(load_register(ROOT / "docs/LICENCES.md"))
    for needed in ("meva", "mevid", "grew", "lfw", "pa100k", "chirla", "market1501", "celeb_reid", "rstpreid", "avenue", "le2i",
                   "yunet", "sface", "insightface", "rethinking-par", "c7-video-anomaly", "c8-fall", "vllm", "alembic", "psycopg"):
        assert needed in ids, needed

