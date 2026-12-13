"""Automated page audit of the web app (Phase A S4).

Signs in once per role on a site of a running server, opens every route of the web app, including
detail pages reached from real ids taken from the site's own API, and records a finding for:

- placeholder text the interface must never show ("None", "null", "undefined", "NaN", "n/a"),
- the stand-in banner (a stand-in model is in use on the site),
- console errors in the browser,
- API calls that answer 4xx or 5xx,
- tables with a header and no rows, where a sentence should say why they are empty,
- a page with no heading, or no sentence under its heading saying what the page is for (U3).

A route the role may not open shows "Not part of your role"; that is expected and is not a finding.
Every page is saved as a screenshot under ``runs/ui_audit/<site>/<role>/``, and the findings go to
``runs/ui_audit/<site>/report.json`` and ``report.md``. The exit code is 1 when there is a finding.

Accounts come from the environment, never from the command line or the code:
``PARALLAX_AUDIT_ACCOUNTS`` lists ``role=pseudonym`` pairs separated by commas, and
``PARALLAX_AUDIT_PASSWORD`` is their password.

    PARALLAX_AUDIT_ACCOUNTS=admin=demoadm,operator=demoop,viewer=demoview PARALLAX_AUDIT_PASSWORD=... \
        python scripts/ui_audit.py --site meva_a
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
APP = ROOT / "frontend" / "src" / "App.tsx"

# Pages outside the signed in app, and the catch-all.
SKIP = {"*", "/signin", "/signup", "/forgot-password", "/reset-password"}
PLACEHOLDER = re.compile(r"(?<![\w-])(None|null|undefined|NaN|n/a)(?![\w-])")
REFUSED = "Not part of your role"
SETTLE_MS = 2500


def app_routes(app_file: Path = APP) -> list[str]:
    """Every route path the web app declares, in order, without the sign in pages and the catch-all."""
    seen: list[str] = []
    for p in re.findall(r'<Route path="([^"]+)"', app_file.read_text(encoding="utf-8")):
        if p not in SKIP and p not in seen:
            seen.append(p)
    return seen


def fill(route: str, ids: dict[str, Optional[str]]) -> Optional[str]:
    """A detail route with a real id put in, or None when the site has no such record yet."""
    out = route
    for key, name in ((":gid", "gid"), (":runId", "run"), (":id", None)):
        if key not in out:
            continue
        name = name or ("case" if "/cases/" in out else "event" if "/events/" in out else "camera")
        if not ids.get(name):
            return None
        out = out.replace(key, ids[name])
    return out


def placeholders(text: str) -> list[str]:
    """Placeholder words in visible text, each with a little of the text around it."""
    out = []
    for m in PLACEHOLDER.finditer(text):
        out.append(text[max(0, m.start() - 40): m.end() + 40].replace("\n", " ").strip())
    return out


def missing_purpose(heading: Optional[str], purpose: Optional[str]) -> Optional[str]:
    """U3: every page names itself and says in one sentence what it is for. Returns the finding's
    detail, or None when the page passes. A purpose of fewer than four words is not a sentence."""
    if not heading or not heading.strip():
        return "no page heading"
    if not purpose or len(purpose.split()) < 4:
        return f"'{heading.strip()[:80]}' has no sentence saying what the page is for"
    return None


def accounts_from_env() -> list[tuple[str, str]]:
    raw = os.environ.get("PARALLAX_AUDIT_ACCOUNTS", "")
    pairs = [tuple(x.split("=", 1)) for x in raw.split(",") if "=" in x]
    if not pairs or not os.environ.get("PARALLAX_AUDIT_PASSWORD"):
        raise SystemExit("set PARALLAX_AUDIT_ACCOUNTS (role=pseudonym,...) and PARALLAX_AUDIT_PASSWORD")
    return [(r.strip(), p.strip()) for r, p in pairs]


def first_ids(request, base: str, site: str) -> dict[str, Optional[str]]:
    """Real ids for the detail pages, read from the site's API with the signed in session."""
    def get(path: str) -> Any:
        r = request.get(f"{base}{path}{'&' if '?' in path else '?'}site={site}")
        return r.json() if r.ok else None

    def pick(rows: Any, key: str) -> Optional[str]:
        if isinstance(rows, dict):
            rows = rows.get("items") or rows.get("results") or rows.get("runs") or []
        rows = rows or []
        return str(rows[0][key]) if rows and isinstance(rows[0], dict) and rows[0].get(key) else None

    return {"gid": pick(get("/api/identities?limit=5"), "global_id"), "case": pick(get("/api/cases?limit=5"), "case_id"),
            "event": pick(get("/api/events?limit=5"), "event_id"), "camera": pick(get("/api/cameras"), "camera_id"),
            "run": pick(get("/api/eval/runs"), "run_id")}


def audit_page(page, base: str, route: str, site: str, shot: Path) -> dict[str, Any]:
    errors: list[str] = []
    failed: list[str] = []
    page.on("console", lambda m: errors.append(m.text[:300]) if m.type == "error" else None)
    page.on("response", lambda r: failed.append(f"{r.status} {r.url.split(base, 1)[-1][:160]}") if "/api/" in r.url and r.status >= 400 else None)
    page.goto(f"{base}{route}?site={site}", wait_until="domcontentloaded")
    # The app shows a boot screen while it checks the session; on a busy server that can outlast
    # the settle time, and a page read then would be judged on the boot screen, not on itself.
    try:
        page.wait_for_selector(".boot", state="detached", timeout=30000)
    except Exception:
        pass
    page.wait_for_timeout(SETTLE_MS)
    main = page.locator("main")
    text = main.inner_text() if main.count() else page.inner_text("body")
    refused = REFUSED in text
    try:
        page.screenshot(path=str(shot), full_page=True, animations="disabled", timeout=45000)
    except Exception:
        # A WebGL page can keep a headless browser from settling for a full page capture; the
        # visible part is enough for the record, and the page's own checks below still run.
        page.screenshot(path=str(shot), animations="disabled", timeout=45000)
    findings: list[dict[str, str]] = []
    if not refused:
        findings += [{"kind": "placeholder", "detail": p} for p in placeholders(text)]
        banner = page.locator(".banner[role=note]")
        if banner.count() and "Stand-in" in banner.first.inner_text():
            findings.append({"kind": "standin_banner", "detail": banner.first.inner_text()[:300]})
        findings += [{"kind": "console_error", "detail": e} for e in errors]
        findings += [{"kind": "api_error", "detail": f} for f in failed]
        empty = page.evaluate("""() => [...document.querySelectorAll('main table')]
            .filter(t => t.querySelector('thead') && !t.querySelector('tbody tr'))
            .map(t => (t.closest('section')?.querySelector('h2,h3')?.textContent || t.querySelector('caption')?.textContent || 'a table').trim())""")
        findings += [{"kind": "empty_table", "detail": e} for e in empty]
        head = page.evaluate("""() => {
            const main = document.querySelector('main') || document.body;
            const h = main.querySelector('h1');
            if (!h) return {heading: null, purpose: null};
            const sub = main.querySelector('.page-sub');
            const after = [...main.querySelectorAll('p')].find(p => h.compareDocumentPosition(p) & Node.DOCUMENT_POSITION_FOLLOWING);
            return {heading: h.textContent, purpose: (sub || after)?.textContent || null};
        }""")
        gap = missing_purpose(head["heading"], head["purpose"])
        if gap:
            findings.append({"kind": "no_purpose", "detail": gap})
    return {"route": route, "refused": refused, "findings": findings, "screenshot": str(shot.relative_to(ROOT)) if shot.is_relative_to(ROOT) else str(shot)}


def run(base: str, site: str, out: Path, accounts: list[tuple[str, str]], password: str) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    routes = app_routes()
    report: dict[str, Any] = {"site": site, "base": base, "started": time.time(), "roles": {}}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for role, pseudonym in accounts:
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            login = ctx.request.post(f"{base}/api/auth/login?site={site}", data={"pseudonym": pseudonym, "password": password})
            if not login.ok:
                report["roles"][role] = {"pseudonym": pseudonym, "error": f"sign in failed with {login.status}"}
                ctx.close()
                continue
            ids = first_ids(ctx.request, base, site)
            folder = out / role
            folder.mkdir(parents=True, exist_ok=True)
            pages = []
            for route in routes:
                concrete = fill(route, ids)
                if concrete is None:
                    pages.append({"route": route, "skipped": "the site has no record for this detail page yet", "findings": []})
                    continue
                page = ctx.new_page()
                name = concrete.strip("/").replace("/", "__") or "home"
                try:
                    pages.append(audit_page(page, base, concrete, site, folder / f"{name}.png"))
                except Exception as e:  # a page that cannot even load is itself a finding
                    pages.append({"route": concrete, "findings": [{"kind": "load_failed", "detail": f"{type(e).__name__}: {e}"[:300]}]})
                finally:
                    page.close()
            report["roles"][role] = {"pseudonym": pseudonym, "ids": ids, "pages": pages}
            ctx.close()
        browser.close()
    report["findings"] = sum(len(pg["findings"]) for r in report["roles"].values() for pg in r.get("pages", [])) + sum(
        1 for r in report["roles"].values() if r.get("error"))
    report["seconds"] = round(time.time() - report["started"])
    return report


def markdown(report: dict[str, Any]) -> str:
    lines = [f"# Page audit of site {report['site']}", "", f"{report['findings']} findings in {report['seconds']} s.", ""]
    for role, r in report["roles"].items():
        lines.append(f"## {role} ({r.get('pseudonym')})")
        if r.get("error"):
            lines += ["", f"- {r['error']}", ""]
            continue
        opened = [pg for pg in r["pages"] if not pg.get("skipped") and not pg.get("refused")]
        lines += ["", f"{len(opened)} pages opened, {sum(1 for pg in r['pages'] if pg.get('refused'))} refused by role, "
                  f"{sum(1 for pg in r['pages'] if pg.get('skipped'))} skipped for lack of a record.", ""]
        for pg in r["pages"]:
            for f in pg["findings"]:
                lines.append(f"- `{pg['route']}` {f['kind']}: {f['detail']}")
        lines.append("")
    return "\n".join(lines) + "\n"


def results_doc(report: dict[str, Any], run_id: str, commit: str) -> dict[str, Any]:
    """The committed record of an audit: counts per role and every finding, without screenshots or record ids."""
    rows, found = [], []
    for role, r in report["roles"].items():
        pages = r.get("pages") or []
        opened = sum(1 for pg in pages if not pg.get("skipped") and not pg.get("refused"))
        rows.append([role, opened, sum(1 for pg in pages if pg.get("refused")), sum(1 for pg in pages if pg.get("skipped")),
                     sum(len(pg["findings"]) for pg in pages) + bool(r.get("error"))])
        if r.get("error"):
            found.append([role, "sign in", "error", r["error"]])
        found += [[role, pg["route"], f["kind"], f["detail"]] for pg in pages for f in pg["findings"]]
    tables = [{"title": f"Pages per role, {report['findings']} findings in all", "columns": ["Role", "Opened", "Refused by role", "Skipped, no record", "Findings"], "rows": rows}]
    if found:
        tables.append({"title": "Findings", "columns": ["Role", "Page", "Kind", "Detail"], "rows": found})
    return {
        "title": f"Page audit on site {report['site']} (A0)",
        "module": "frontend",
        "description": ("Every page of the web app opened in a browser as each role, with real records filled in. A finding is placeholder text, a stand-in banner, "
                        "a console error, a failed API call, an empty table, a page without a heading or purpose sentence, or a page that does not load."),
        "source": f"scripts/ui_audit.py --site {report['site']}, run {run_id}, code commit {commit}",
        "run_id": run_id,
        "code_commit": commit,
        "findings": report["findings"],
        "notes": ["A page is refused when the role may not open it, which is the intended answer. A page is skipped when the site has no record of its kind.",
                  "The audit checks that pages load and are filled in. It does not judge whether the numbers on them are right."],
        "tables": tables,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--site", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--results", action="store_true", help="also write results/ui_audit_<site>.json, the record kept in the repository")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    out = Path(a.out or ROOT / "runs" / "ui_audit" / a.site)
    out.mkdir(parents=True, exist_ok=True)
    report = run(a.base.rstrip("/"), a.site, out, accounts_from_env(), os.environ["PARALLAX_AUDIT_PASSWORD"])
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text(markdown(report), encoding="utf-8")
    if a.results:
        from parallax.pipelines.evaluation.results import code_commit

        run_id = f"audit-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(report['started']))}"
        doc = results_doc(report, run_id, code_commit())
        (ROOT / "results" / f"ui_audit_{a.site}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{report['findings']} findings; report in {out / 'report.md'}")
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
