"""Make every alert kind of a site reach administrators by push, for the P1 acceptance.

The P1 acceptance raises one alert of each kind with the test signal endpoint and checks that it
reaches a phone or browser. The "Test the rules" buttons aim at the first rule of each kind that is
on, so this script makes sure such a rule exists for all five kinds and that it sends to the
administrators by push as well as on the web. Existing rules keep their condition and recipients;
the administrator recipient is only added. Rules are saved through the rule book, so every change
is logged. Restart the server afterwards, because a running server keeps the rules it read.

    python scripts/p1_push_rules.py --site configs/sites/meva_a.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ACTOR = "p1-acceptance-setup"


def missing_rules(first_camera: str) -> dict[str, dict[str, Any]]:
    """A rule for each kind a site may lack, in the form the rule book saves."""
    return {
        "identity": {"rule_id": "p1-watchlist", "name": "Watchlist sightings", "kind": "identity", "condition": {"watchlist": True},
                     "severity": "high", "cooldown_s": 600},
        "movement": {"rule_id": "p1-zone-entry", "name": f"Someone enters the view of {first_camera}", "kind": "movement",
                     "condition": {"type": "zone_entry", "camera_id": first_camera}, "severity": "medium", "cooldown_s": 600},
        "analytics": {"rule_id": "p1-occupancy", "name": "Occupancy above 10", "kind": "analytics",
                      "condition": {"metric": "occupancy", "op": ">", "threshold": 10}, "severity": "medium", "cooldown_s": 600},
    }


def with_admin_push(recipients: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The recipients with administrators on web and push, keeping everyone already there."""
    out = [dict(r) for r in recipients]
    for r in out:
        if r.get("role") == "admin":
            r["channels"] = sorted(set(r.get("channels") or ["web"]) | {"web", "push"})
            return out
    return out + [{"role": "admin", "channels": ["web", "push"]}]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, required=True)
    args = ap.parse_args(argv)

    from parallax.alerts.rules import KINDS, RuleBook
    from parallax.core.config import load_settings
    from parallax.core.context import Context

    settings = load_settings(args.site)
    ctx = Context.from_settings(settings)
    book = RuleBook(ctx)
    first_camera = settings.cameras[0].camera_id if settings.cameras else ""
    changed = []
    for kind in KINDS:
        rules = book.enabled(kind)
        data = rules[0].model_dump(mode="json") if rules else missing_rules(first_camera).get(kind)
        if data is None:
            print(f"no rule of kind {kind} and no template for it; skipped")
            continue
        data["recipients"] = with_admin_push(data.get("recipients") or [])
        saved = book.save({k: v for k, v in data.items() if k not in ("updated_by", "updated_at")}, ACTOR)
        changed.append({"kind": kind, "rule_id": saved.rule_id, "name": saved.name, "recipients": [r.model_dump(mode="json") for r in saved.recipients]})
    ctx.log.append("p1_push_rules_set", ACTOR, {"rules": [c["rule_id"] for c in changed]})
    print(json.dumps(changed, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
