"""P2: the public analytics of a site checked against its ground truth, over the site's whole range.

Occupancy is the one analytic MEVA can check today. MEVA actor ids are track ids, so they do not
count people, but the most single person activities with distinct actors running at one moment is a
number of people who were certainly there, and the platform must count at least that many in the
clip; a clip below the bound shows that people were missed or merged. The bound is weak, so passing
it is a modest claim. Activity counts are listed beside the labelled activities but not scored,
because no detected event kind maps to a MEVA activity class yet. Flows and dwell are checked by P3
against the GPS logs (``parallax spatial evaluate``), and the unknown person rate has no truth on MEVA.

    python scripts/p2_analytics_truth.py --site meva_a --out results/analytics_meva_a.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def summarise(occ: dict, acts: dict) -> dict:
    """The results table from one occupancy and one activity count answer."""
    tc = occ.get("truth_check") or {}
    clips = tc.get("clips") or []
    gaps = [c["labelled_lower_bound"] - c["measured_people"] for c in clips if c["below_lower_bound"]]
    labelled = acts.get("labelled") or []
    return {
        "clips_checked": tc.get("clips_checked", 0),
        "clips_below_lower_bound": tc.get("clips_below_lower_bound", 0),
        "clips_not_replayed": tc.get("clips_not_replayed", 0),
        "share_below_lower_bound": round(tc["clips_below_lower_bound"] / tc["clips_checked"], 4) if tc.get("clips_checked") else None,
        "median_people_missing_when_below": sorted(gaps)[len(gaps) // 2] if gaps else 0,
        "labelled_activities": sum(r["count"] for r in labelled),
        "detected_events": sum(r["count"] for r in acts.get("rows") or []),
        "activity_kinds_scored": len(acts.get("matched_kinds") or []),
    }


def main(argv: list[str] | None = None) -> int:
    from parallax.analytics import public
    from parallax.cli.data_cmd import load_context

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ctx = load_context(a.site)
    occ = public.occupancy(ctx)
    acts = public.activity_counts(ctx)
    s = summarise(occ, acts)
    doc = {
        "title": f"P2: public analytics against ground truth on {a.site}",
        "module": "analytics",
        "description": ("Occupancy per labelled clip against the MEVA lower bound (the most labelled people at one moment), over the "
                        "site's whole stored range. Activity counts are shown beside the labels but not scored until a detected kind "
                        "maps to a MEVA activity class. Flows and dwell are checked by P3 against GPS."),
        "source": f"scripts/p2_analytics_truth.py on the {a.site} store",
        "notes": [occ.get("truth_check", {}).get("note", "no truth on this site"),
                  "The bound only counts people the labels show at the same moment, so it is weak and passing it is a modest claim."],
        "tables": [{"title": "Checks", "columns": ["Check", "Value"], "rows": [
            ["Labelled clips checked for occupancy", s["clips_checked"]],
            ["Labelled clips not processed by the pipeline, so not checked", s["clips_not_replayed"]],
            ["Clips with fewer people counted than the labels prove were there", s["clips_below_lower_bound"]],
            ["Share of clips below the lower bound", s["share_below_lower_bound"]],
            ["Median people missing in a clip below the bound", s["median_people_missing_when_below"]],
            ["Labelled MEVA activities in range", s["labelled_activities"]],
            ["Events the modules raised in range", s["detected_events"]],
            ["Activity kinds scored against the labels", s["activity_kinds_scored"]],
        ]}],
        "clips": (occ.get("truth_check") or {}).get("clips", []),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
