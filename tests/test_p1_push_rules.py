"""The P1 setup adds administrators by push without dropping anyone a rule already alerts."""

import importlib.util
from pathlib import Path

from parallax.alerts.rules import AlertRule

spec = importlib.util.spec_from_file_location("p1", Path(__file__).resolve().parents[1] / "scripts/p1_push_rules.py")
p1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1)


def test_admin_push_is_added_and_others_are_kept():
    out = p1.with_admin_push([{"role": "operator", "channels": ["web"]}])
    assert {"role": "operator", "channels": ["web"]} in out and {"role": "admin", "channels": ["web", "push"]} in out
    again = p1.with_admin_push(out)
    assert sum(1 for r in again if r.get("role") == "admin") == 1


def test_the_rules_it_creates_are_valid():
    for data in p1.missing_rules("G326").values():
        AlertRule(**data)
