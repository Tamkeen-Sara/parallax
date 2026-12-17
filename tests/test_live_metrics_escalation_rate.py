"""Escalation rate must never be computed as a count divided by a floor of 1.

A floor of 1 instead of a proper (divisor > 0) guard let a stray escalated count, left over from
before a tier1 counter reset, turn into a rate over 1 once there were no tier1 events to divide
by. The Grafana panel for this metric uses the ``percentunit`` unit, which multiplies by 100 for
display, so a raw value of 100 (instead of the intended 0) showed as 10000%.
"""

from types import SimpleNamespace

from parallax.live.runtime import Runtime


def _stub_runtime(tier1: int, escalated: int) -> SimpleNamespace:
    return SimpleNamespace(
        anomaly=SimpleNamespace(counters={"tier1": tier1, "escalated": escalated}),
        metrics={"cases": 0, "alerts": 0, "frames": {}},
        reid=SimpleNamespace(status=lambda: {}),
        search=SimpleNamespace(status=lambda: {}),
        running=True,
    )


def test_escalation_rate_is_zero_with_no_tier1_events_even_if_escalated_is_stale():
    rt = _stub_runtime(tier1=0, escalated=7)
    m = Runtime.live_metrics(rt)
    assert m["escalation_rate"] == 0.0, "no tier1 base means no rate, not escalated / 1"


def test_escalation_rate_divides_normally_once_there_are_tier1_events():
    rt = _stub_runtime(tier1=10, escalated=2)
    m = Runtime.live_metrics(rt)
    assert m["escalation_rate"] == 0.2
