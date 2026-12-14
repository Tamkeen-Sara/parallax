"""Measure the web app's loading order and 3D frame rate, and write results/frontend_perf.json (U2a).

Phase A asks two things of the 3D pages: the 3D bundle loads after the first paint, so a page that
has no 3D scene never waits for three.js, and the scenes run at 50 frames per second on the lab
workstation and on a mid range laptop. This script opens each route in Chromium with Playwright,
signed in, and records:

- the first contentful paint, and whether any file of the 3D chunk was requested before it;
- for a 3D route, the frames per second over a fixed window once the scene is up, counted with
  requestAnimationFrame inside the page, and the WebGL renderer the browser used, because a headless
  browser without a GPU renders WebGL in software and its numbers say nothing about a real screen.

The account comes from ``PARALLAX_AUDIT_ACCOUNTS`` (its admin entry) and ``PARALLAX_AUDIT_PASSWORD``,
as for the page audit. Run it against a running server:

    python scripts/frontend_perf.py --site meva_a --machine "laptop, Intel i5 8th gen, integrated GPU"
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

THREE_ROUTES = ["/", "/monitor/site", "/investigate/people/{gid}/replay"]
PLAIN_ROUTES = ["/monitor/live", "/investigate/people", "/admin/evaluation"]
TARGET_FPS = 50.0

FPS_PROBE = """async (seconds) => {
  const frames = [];
  const start = performance.now();
  await new Promise((done) => {
    const tick = (t) => { frames.push(t); if (t - start < seconds * 1000) requestAnimationFrame(tick); else done(); };
    requestAnimationFrame(tick);
  });
  const gaps = frames.slice(1).map((t, i) => t - frames[i]).sort((a, b) => a - b);
  const span = (frames[frames.length - 1] - frames[0]) / 1000;
  return { fps: (frames.length - 1) / span, p95_frame_ms: gaps[Math.floor(gaps.length * 0.95)] || null, frames: frames.length };
}"""

RENDERER_PROBE = """() => {
  const c = document.createElement("canvas");
  const gl = c.getContext("webgl2") || c.getContext("webgl");
  if (!gl) return null;
  const ext = gl.getExtension("WEBGL_debug_renderer_info");
  return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
}"""

PAINT_PROBE = """() => {
  const fcp = performance.getEntriesByName("first-contentful-paint")[0];
  const three = performance.getEntriesByType("resource").filter((r) => /\\/assets\\/three-/.test(r.name));
  return { fcp_ms: fcp ? fcp.startTime : null, three_requested_ms: three.length ? Math.min(...three.map((r) => r.startTime)) : null };
}"""


def software_renderer(renderer: Optional[str]) -> bool:
    """Whether the browser drew WebGL without a GPU (SwiftShader or a basic render driver)."""
    r = (renderer or "").lower()
    return any(k in r for k in ("swiftshader", "llvmpipe", "software", "basic render"))


def verdict(route: dict[str, Any]) -> list[str]:
    """What a measured route fails of the U2a requirements, in plain words; empty when it passes."""
    out = []
    fcp, three = route.get("fcp_ms"), route.get("three_requested_ms")
    if three is not None and fcp is not None and three < fcp:
        out.append("the 3D chunk was requested before the first paint")
    if route.get("three_expected") is False and three is not None:
        out.append("a page without a 3D scene downloaded the 3D chunk")
    fps = route.get("fps")
    if fps is not None and fps < TARGET_FPS and not route.get("software_webgl"):
        out.append(f"{fps:.0f} frames per second, below {TARGET_FPS:.0f}")
    return out


def measure(base: str, site: str, user: str, password: str, seconds: float, headed: bool) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    import requests

    s = requests.Session()
    tok = s.post(f"{base}/api/auth/login?site={site}", json={"pseudonym": user, "password": password}, timeout=30).json()["token"]
    ids = s.get(f"{base}/api/identities?limit=1&site={site}", headers={"authorization": f"Bearer {tok}"}, timeout=30).json()
    gid = (ids[0] if isinstance(ids, list) and ids else {}).get("global_id")
    routes = []
    with sync_playwright() as p:
        # The GPU switches let a headless Chromium use the graphics card where one is present.
        browser = p.chromium.launch(headless=not headed, args=["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11"])
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        ctx.request.post(f"{base}/api/auth/login?site={site}", data={"pseudonym": user, "password": password})
        page = ctx.new_page()
        renderer = None
        for route in THREE_ROUTES + PLAIN_ROUTES:
            if "{gid}" in route:
                if not gid:
                    routes.append({"route": route, "skipped": "the site has no identity yet"})
                    continue
                route = route.replace("{gid}", gid)
            page.goto(f"{base}{route}?site={site}", wait_until="load")
            is3d = route in ("/", "/monitor/site") or route.endswith("/replay")
            row: dict[str, Any] = {"route": route, "three_expected": is3d}
            if is3d:
                try:
                    page.wait_for_selector("canvas", timeout=30000)
                    page.wait_for_timeout(1500)  # the fly-in settles
                    row.update(page.evaluate(FPS_PROBE, seconds))
                except Exception as e:  # no canvas means the still-image fallback was shown
                    row["fps_error"] = f"{type(e).__name__}: {str(e)[:120]}"
                renderer = renderer or page.evaluate(RENDERER_PROBE)
            else:
                page.wait_for_timeout(1000)
            row.update(page.evaluate(PAINT_PROBE))
            row["software_webgl"] = software_renderer(renderer)
            row["problems"] = verdict(row)
            routes.append(row)
            # A fresh page per route, so resource timings belong to that route alone.
            page.close()
            page = ctx.new_page()
        browser.close()
    return {"renderer": renderer, "software_webgl": software_renderer(renderer), "routes": routes}


def to_results(measured: dict[str, Any], site: str, machine: str, commit: str) -> dict[str, Any]:
    rows = []
    for r in measured["routes"]:
        if r.get("skipped"):
            rows.append([r["route"], "", "", "", "", r["skipped"]])
            continue
        fps = r.get("fps")
        rows.append([
            r["route"],
            round(r["fcp_ms"]) if r.get("fcp_ms") is not None else "not painted",
            "no" if r.get("three_requested_ms") is None else ("after" if (r.get("fcp_ms") or 0) <= r["three_requested_ms"] else "before"),
            round(fps, 1) if fps is not None else "no 3D scene",
            round(r["p95_frame_ms"], 1) if r.get("p95_frame_ms") is not None else "",
            "; ".join(r.get("problems") or []) or "meets U2a",
        ])
    notes = [
        f"Measured on {machine}, WebGL renderer {measured['renderer'] or 'none'}, at 1440 by 900 pixels.",
        "Frames per second are counted with requestAnimationFrame over a fixed window after the scene has settled.",
    ]
    if measured["software_webgl"]:
        notes.append("The browser drew WebGL in software, without the GPU, so these frame rates are a floor and do not show what a screen with a GPU reaches; run the script headed (--headed) on the target machine.")
    return {
        "title": "Web app loading order and 3D frame rate",
        "module": "frontend",
        "description": "First paint, whether the 3D chunk waits for it, and the 3D frame rate per route (U2a target: 50 frames per second).",
        "source": f"scripts/frontend_perf.py on site {site}, code commit {commit}, {time.strftime('%Y-%m-%d')}",
        "notes": notes,
        "tables": [{"title": machine, "columns": ["Route", "First paint, ms", "3D chunk fetched", "Frames per second", "95th percentile frame, ms", "Result"], "rows": rows}],
    }


def main() -> None:
    from parallax.pipelines.evaluation.results import code_commit

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--site", required=True)
    ap.add_argument("--machine", default=f"{platform.node()} ({platform.processor() or platform.machine()})")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--headed", action="store_true", help="open a visible browser window, which always uses the GPU")
    ap.add_argument("--out", default=str(ROOT / "results" / "frontend_perf.json"))
    a = ap.parse_args()
    accounts = dict(x.split("=", 1) for x in os.environ["PARALLAX_AUDIT_ACCOUNTS"].split(","))
    measured = measure(a.base.rstrip("/"), a.site, accounts["admin"], os.environ["PARALLAX_AUDIT_PASSWORD"], a.seconds, a.headed)
    doc = to_results(measured, a.site, a.machine, code_commit(ROOT))
    Path(a.out).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    for row in doc["tables"][0]["rows"]:
        print(" | ".join(str(c) for c in row))
    print("renderer:", measured["renderer"], "->", a.out)


if __name__ == "__main__":
    main()
