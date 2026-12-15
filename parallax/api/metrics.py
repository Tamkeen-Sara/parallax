"""The Prometheus page of one site: frame rate, latency per stage, tiers, escalation and model versions.

Every sample carries a ``site`` label, and per camera or per stage values carry a ``camera`` or
``stage`` label, so one Prometheus and one set of Grafana dashboards serve every site of a server.
Prometheus scrapes each site with ``/metrics?site=<id>``. Model versions are an info metric with
value 1 whose labels name the bundle, as is usual for versions in Prometheus.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from parallax.pipelines.evaluation.prometheus import _name  # one rule for valid metric names

log = logging.getLogger("parallax.metrics")

HELP = {
    "up": "1 while the site's live pipeline is running.",
    "camera_fps": "Frames processed per second, per camera (smoothed).",
    "camera_frames_total": "Frames processed since the server started, per camera.",
    "stage_latency_ms": "Latency of one frame per pipeline stage in milliseconds (smoothed); stage total is the whole frame.",
    "tier_total": "Events per tier of the cascade since the server started: tier1 flagged, escalated, tier2 and tier3 cases.",
    "escalation_rate": "Escalated events divided by tier 1 events.",
    "case_queue": "Cases waiting for the reasoning agent.",
    "cases_total": "Cases closed by the reasoning agent since the server started.",
    "alerts_total": "Alerts raised since the server started.",
    "model_info": "The model version a module runs; the value is always 1.",
    "reid_threshold": "Module 2's accept and reject thresholds and its margin.",
    "reid_identities": "Person ids Module 2 holds.",
    "monitor": "Live quality monitors computed from the store.",
}


def _esc(v: Any) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", " ").replace('"', '\\"')


class _Page:
    def __init__(self, site: str):
        self.site = site
        self.families: dict[str, tuple[str, list[str]]] = {}

    def add(self, metric: str, value: Any, kind: str = "gauge", /, **labels: Any) -> None:
        if isinstance(value, bool):
            value = int(value)
        if not isinstance(value, (int, float)):
            return
        full = _name(f"parallax_{metric}")
        lab = ",".join(f'{k}="{_esc(v)}"' for k, v in {"site": self.site, **labels}.items() if v is not None)
        fam = self.families.setdefault(full, (kind, []))
        fam[1].append(f"{full}{{{lab}}} {float(value):g}")

    def text(self) -> str:
        out = []
        for full, (kind, lines) in self.families.items():
            short = full[len("parallax_"):]
            if short in HELP:
                out.append(f"# HELP {full} {HELP[short]}")
            out.append(f"# TYPE {full} {kind}")
            out.extend(lines)
        return "\n".join(out) + "\n"


def model_versions(ctx: Any, rt: Optional[Any] = None) -> list[dict[str, str]]:
    """The production version of every registered component, plus what the running modules loaded."""
    rows = []
    for key, entry in sorted((ctx.registry.list() or {}).items()):
        module, _, component = key.partition("/")
        version = entry.get("production")
        if not version:
            continue
        info = (entry.get("versions") or {}).get(version, {})
        rows.append({"module": module, "component": component, "version": version, "name": str(info.get("name") or ""),
                     "licence": str(info.get("licence_tag") or ""), "source": "registry"})
    if rt is not None:
        reid = getattr(rt, "reid", None)
        if reid is not None:
            rows.append({"module": "reid", "component": "appearance", "version": "", "name": reid.embedder.name, "licence": "", "source": "loaded"})
            rows.append({"module": "reid", "component": "gait", "version": "", "name": reid.gait.name, "licence": "", "source": "loaded"})
            rows.append({"module": "reid", "component": "calibration", "version": "", "name": str(getattr(reid, "calibration_source", "")),
                         "licence": "", "source": "loaded"})
    agent = getattr(ctx.settings, "agent", None)
    if agent is not None:
        rows.append({"module": "orchestrator", "component": "agent", "version": "", "name": f"{agent.provider}:{agent.model}", "licence": "", "source": "config"})
    return rows


def site_metrics_text(ctx: Any, rt: Any) -> str:
    """Prometheus text for one site's live pipeline."""
    m = rt.live_metrics()
    page = _Page(ctx.settings.site)
    page.add("up", bool(m.get("running")))
    for cam, v in (m.get("fps") or {}).items():
        page.add("camera_fps", v, camera=cam)
    for cam, v in (m.get("frames") or {}).items():
        page.add("camera_frames_total", v, "counter", camera=cam)
    for stage, v in (m.get("latency_ms") or {}).items():
        page.add("stage_latency_ms", v, stage=stage)
    for tier, v in (m.get("tier_counts") or {}).items():
        page.add("tier_total", v, "counter", tier=tier)
    page.add("escalation_rate", m.get("escalation_rate"))
    page.add("case_queue", m.get("queue"))
    page.add("cases_total", m.get("cases"), "counter")
    page.add("alerts_total", m.get("alerts"), "counter")
    reid = m.get("reid") or {}
    for k, v in (reid.get("thresholds") or {}).items():
        page.add("reid_threshold", v, which=k)
    page.add("reid_identities", reid.get("identities"))
    for row in model_versions(ctx, rt):
        page.add("model_info", 1, **row)
    try:
        from parallax.pipelines.evaluation.evaluators import compute_live_monitors

        for k, v in compute_live_monitors(ctx).items():
            page.add("monitor", v, name=k)
    except Exception:  # a monitor that cannot be computed must not hide the rest of the page
        # Logged to the process log, not the event log, because Prometheus scrapes every few seconds.
        log.warning("live monitors failed on site %s", ctx.settings.site, exc_info=True)
    return page.text()
