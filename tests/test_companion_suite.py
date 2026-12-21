"""The companion_prior suite scorer and its gate, on hand made rows (no footage needed)."""

import datetime as dt
import json

from parallax.core.strict import strict_enabled
from parallax.pipelines.evaluation.companion import scenario_settings, score
from parallax.pipelines.evaluation.runner import check_mark

DAY = 86400.0
T0 = 1788000000.0
TEST_DAY = T0 + 6 * DAY


def test_the_scenario_site_is_exempt_from_strict_models_mode(tmp_path):
    """The scenario intentionally uses several stand-ins (ground truth boxes and keypoints, the
    auto appearance embedder, sqlite), so its site name must start with "demo", the only thing
    strict_enabled checks to exempt a synthetic site. A site named merely *containing* "demo"
    elsewhere is not exempt and every run of this suite would raise StrictModelsError."""
    footage = tmp_path / "footage"
    footage.mkdir()
    (footage / "index.json").write_text(json.dumps([{"camera_id": "c1", "source": "c1.mp4", "start_time": "2026-01-01T00:00:00"}]))
    settings = scenario_settings(footage, tmp_path / "work", prior=False)
    assert settings.site.startswith("demo")
    assert not strict_enabled(settings)


def row(tid, gt, gid, verdict, start, supported=False):
    return {"tracklet_id": tid, "gt_identity": gt, "global_id": gid, "verdict": verdict, "start_ts": start, "attributes": {"identity": {"companion_supported": supported}}}


def run_doc(rows, identities=3):
    return {"tracklets": rows, "identities": identities, "companion_log": [], "edges": []}


def day_of(ts):
    return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def base_rows():
    return [row(f"t{i}", g, f"P{k}", "known", T0 + i) for i, (g, k) in enumerate([("A", 1), ("B", 2), ("C", 3)] * 4)]


def test_scorer_counts_recovered_identities_and_converted_abstentions():
    off = base_rows() + [row("x1", "B", None, "ambiguous", TEST_DAY), row("x2", "D", None, "ambiguous", TEST_DAY + 5)]
    on = base_rows() + [row("x1", "B", "P2", "known", TEST_DAY, True), row("x2", "D", None, "ambiguous", TEST_DAY + 5)]
    res = score(run_doc(off), run_doc(on), day_of(TEST_DAY))
    m = res["metrics"]
    assert m["ambiguous_tracklets_prior_off"] == 2 and m["identities_recovered"] == 1 and m["abstentions_converted"] == 1
    assert m["wrong_id_rate_increase"] == 0 and m["wrong_conversions"] == 0
    assert res["details"]["synthetic"] is True


def test_the_gate_fails_when_the_prior_raises_the_wrong_id_rate():
    off = base_rows() + [row("x1", "B", None, "ambiguous", TEST_DAY), row("x2", "D", None, "ambiguous", TEST_DAY + 5)]
    # The prior wrongly gives the stranger D the id of B.
    on = base_rows() + [row("x1", "B", "P2", "known", TEST_DAY, True), row("x2", "D", "P2", "known", TEST_DAY + 5, True)]
    m = score(run_doc(off), run_doc(on), day_of(TEST_DAY))["metrics"]
    assert m["wrong_conversions"] == 1 and m["wrong_id_rate_increase"] > 0.02
    assert not check_mark(m["wrong_id_rate_increase"], "<=0.02")
    assert check_mark(m["identities_recovered"], ">=1")


def test_the_gate_fails_when_the_prior_creates_an_identity():
    m = score(run_doc(base_rows(), 3), run_doc(base_rows(), 4), "2000-01-01")["metrics"]
    assert not check_mark(m["identities_created_increase"], "<=0")
