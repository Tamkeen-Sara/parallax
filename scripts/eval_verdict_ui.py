"""A small web page to set reviewer verdicts with a dropdown, without running any tests again.

It lists every gated metric of the saved eval reports with its benchmark and current value. Choosing
pass or fail and pressing Save writes the verdict to configs/eval_verdicts.yaml (in git, so it stays
for every run and every team member) and publishes that site's saved report to the Pushgateway at
once, so the Grafana dashboard shows it within a few seconds.

Which report belongs to which site is chosen on the page and kept in runs/eval/sources.json.

Start it with the monitoring stack (docker compose --profile monitoring up -d), or on its own:
  python scripts/eval_verdict_ui.py
Then open http://localhost:9092
"""
import argparse
import html
import json
import sys
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_publish  # noqa: E402
import eval_verdict  # noqa: E402

SOURCES_FILE = Path("runs/eval/sources.json")


# ---------- reports and sources ----------

def discover_reports() -> list[str]:
    found = sorted(Path("runs/eval").glob("*/report.json")) + sorted(Path("results").glob("eval_*.json"))
    return [p.as_posix() for p in found]


def guess_site(path: str) -> str | None:
    """Site id for a report: from report_dir (runs/<site>/eval/...) or the results file name."""
    p = Path(path)
    if p.name.startswith("eval_") and p.parent.name == "results":
        return p.stem[len("eval_"):]
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    parts = str(doc.get("report_dir") or "").replace("\\", "/").split("/")
    guess = parts[1] if len(parts) > 2 and parts[0] == "runs" else None
    if not guess:
        return None
    known = [q.stem[len("eval_"):] for q in Path("results").glob("eval_*.json")]
    exact = [k for k in known if k == guess]
    close = [k for k in known if k.startswith(guess)]
    return (exact or close or [guess])[0]


def load_sources() -> dict:
    if SOURCES_FILE.exists():
        try:
            return json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
        except ValueError:
            pass
    # First start: for each site, a full report.json beats a results summary, and a newer run
    # (run ids start with the time, so they sort by time) beats an older one.
    sources: dict = {}
    rank = lambda p: (p.endswith("report.json"), p)  # noqa: E731
    for path in discover_reports():
        site = guess_site(path)
        if site and (site not in sources or rank(path) > rank(sources[site])):
            sources[site] = path
    return sources


def save_sources(sources: dict) -> None:
    SOURCES_FILE.parent.mkdir(parents=True, exist_ok=True)
    SOURCES_FILE.write_text(json.dumps(sources, indent=2), encoding="utf-8")


def rows_for(site: str, path: str) -> tuple[dict, list]:
    run = eval_publish.load(path)
    suites = eval_publish.load_suites()
    out = []
    for r in run["results"]:
        info_s = suites.get(r["suite"], {"module": "other", "pass_marks": {}})
        module = r.get("module") or info_s["module"]
        marks = eval_publish.marks_for(r, info_s) if r["status"] in ("pass", "fail") else {}
        for metric, (op, mark) in sorted(marks.items()):
            value = (r.get("metrics") or {}).get(metric)
            auto = (r.get("checks") or {}).get(metric, {}).get("ok")
            out.append({"site": site, "module": module, "suite": r["suite"], "metric": metric, "op": op,
                        "mark": mark, "value": value, "auto": auto,
                        "reason_mark": (r.get("pass_mark_reasons") or {}).get(metric, "")})
    return run, out


# ---------- page ----------

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Parallax verdicts</title>
<style>
:root{--bg:#111217;--panel:#181b1f;--line:#2c3235;--text:#d8d9da;--muted:#8e8e8e;--blue:#5794f2;--green:#56a64b;--red:#e02f44;--orange:#ff9830}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 Inter,Segoe UI,Roboto,sans-serif}
header{display:flex;gap:16px;align-items:center;padding:14px 24px;border-bottom:1px solid var(--line);background:var(--panel);position:sticky;top:0;z-index:2}
header h1{font-size:18px;margin:0;font-weight:600}header .grow{flex:1}
a{color:var(--blue)}input,select,button{font:inherit;color:var(--text);background:#0b0c0e;border:1px solid var(--line);border-radius:4px;padding:5px 8px}
button{background:var(--blue);border-color:var(--blue);color:#fff;cursor:pointer;font-weight:600}button:disabled{opacity:.45;cursor:default}
main{padding:16px 24px 48px;max-width:1500px;margin:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:6px;margin:0 0 18px}
.card h2{font-size:15px;margin:0;padding:10px 14px;border-bottom:1px solid var(--line);display:flex;gap:10px;align-items:center}
.card h2 .tag{font-size:12px;color:var(--muted);font-weight:400}
table{width:100%;border-collapse:collapse;table-layout:fixed}.grid th:nth-child(1){width:16%}.grid th:nth-child(2){width:12%}.grid th:nth-child(3){width:4%}.grid th:nth-child(4){width:7%}.grid th:nth-child(5){width:7%}.grid th:nth-child(6){width:9%}.grid th:nth-child(7){width:9%}.grid th:nth-child(8){width:20%}.grid th:nth-child(9){width:7%}.grid th:nth-child(10){width:9%}.grid td{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.grid td.state{white-space:normal}th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}
th{color:var(--muted);font-weight:500;font-size:12px;text-transform:uppercase;letter-spacing:.03em}
td.num{font-variant-numeric:tabular-nums;text-align:right}tr:last-child td{border-bottom:0}
.cur{color:var(--blue);font-weight:600}.bm{color:#b7b7b7}.muted{color:var(--muted);font-size:12px}
select.v-pass{border-color:var(--green);color:var(--green)}select.v-fail{border-color:var(--red);color:var(--red)}
input.reason{width:100%}.state{font-size:12px;white-space:nowrap}.ok{color:var(--green)}.err{color:var(--red)}.warn{color:var(--orange)}
.bar{position:relative;height:8px;background:#22252b;border-radius:4px;min-width:110px}
.bar i{position:absolute;top:0;bottom:0;left:0;background:var(--blue);border-radius:4px}.bar b{position:absolute;top:-3px;bottom:-3px;width:2px;background:#d8d9da}
.sources{table-layout:auto;width:auto}.sources td{border:0;padding:4px 14px}.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;background:#22252b}
</style></head><body>
<header><h1>Parallax verdicts</h1><span class="muted">Your verdict replaces the automatic result on the dashboard and stays for every run until you change it.</span>
<span class="grow"></span><label class="muted">Your name <input id="by" size="10" placeholder="e.g. sana"></label>
<a href="__GRAFANA__" target="_blank">Open dashboard</a></header>
<main>__BODY__</main>
<script>
const by = document.getElementById('by');
try { by.value = localStorage.getItem('parallax-verdict-by') || ''; } catch (e) {}
by.addEventListener('change', () => { try { localStorage.setItem('parallax-verdict-by', by.value.trim()); } catch (e) {} });
function colour(sel){ sel.classList.remove('v-pass', 'v-fail'); if (sel.value) sel.classList.add('v-' + sel.value); }
document.querySelectorAll('select.verdict').forEach(s => { colour(s); s.addEventListener('change', () => { colour(s); dirty(s); }); });
document.querySelectorAll('input.reason').forEach(i => i.addEventListener('input', () => dirty(i)));
function dirty(el){ const tr = el.closest('tr'); tr.querySelector('button').disabled = false; tr.querySelector('.state').textContent = 'not saved'; tr.querySelector('.state').className = 'state warn'; }
async function post(url, body){
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Parallax': '1'}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({error: 'bad reply'})); if (!r.ok) throw new Error(j.error || r.status); return j;
}
document.querySelectorAll('button.save').forEach(b => b.addEventListener('click', async () => {
  const tr = b.closest('tr'), st = tr.querySelector('.state');
  const verdict = tr.querySelector('select.verdict').value, reason = tr.querySelector('input.reason').value.trim();
  if (verdict && !reason) { st.textContent = 'a reason is needed'; st.className = 'state err'; return; }
  if (verdict && !by.value.trim()) { st.textContent = 'enter your name at the top'; st.className = 'state err'; by.focus(); return; }
  b.disabled = true; st.textContent = 'saving...'; st.className = 'state muted';
  try {
    const j = await post('/api/verdict', {site: tr.dataset.site, suite: tr.dataset.suite, metric: tr.dataset.metric, verdict, reason, by: by.value.trim()});
    st.textContent = j.message; st.className = 'state ok';
  } catch (e) { st.textContent = 'not saved: ' + e.message; st.className = 'state err'; b.disabled = false; }
}));
document.querySelectorAll('select.source').forEach(s => s.addEventListener('change', async () => {
  const st = s.parentElement.querySelector('.state'); st.textContent = 'publishing...'; st.className = 'state muted';
  try { await post('/api/source', {site: s.dataset.site, path: s.value}); location.reload(); }
  catch (e) { st.textContent = e.message; st.className = 'state err'; }
}));
</script></body></html>"""


def fmt(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:,.0f}"
    return "n/a"


def bar(value, mark):
    if not isinstance(value, (int, float)) or not isinstance(mark, (int, float)):
        return ""
    top = max(abs(value), abs(mark), 1e-9) * 1.15
    return (f'<div class="bar" title="blue: current, white line: benchmark"><i style="width:{max(0, value) / top * 100:.1f}%"></i>'
            f'<b style="left:{max(0, mark) / top * 100:.1f}%"></b></div>')


def render(gateway_note: str, grafana: str) -> str:
    sources = load_sources()
    verdicts = eval_publish.load_verdicts()
    reports = discover_reports()
    e = html.escape
    parts = ['<div class="card"><h2>Reports in use <span class="tag">Choosing another report publishes it at once. '
             'Nothing is run again.</span></h2><table class="sources">']
    for site in sorted(sources):
        opts = "".join(f'<option value="{e(p)}"{" selected" if p == sources[site] else ""}>{e(p)}</option>' for p in reports)
        parts.append(f'<tr><td><span class="pill">{e(site)}</span></td><td><select class="source" data-site="{e(site)}">{opts}</select> '
                     f'<span class="state"></span></td></tr>')
    if not sources:
        parts.append('<tr><td class="err">No reports found under runs/eval/ or results/.</td></tr>')
    parts.append(f'</table><p class="muted" style="padding:0 14px 10px">{e(gateway_note)}</p></div>')

    for site in sorted(sources):
        try:
            run, rows = rows_for(site, sources[site])
        except Exception as ex:  # a broken file should not take the page down
            parts.append(f'<div class="card"><h2>{e(site)}</h2><p class="err" style="padding:10px 14px">Cannot read {e(sources[site])}: {e(str(ex))}</p></div>')
            continue
        by_module: dict = {}
        for r in rows:
            by_module.setdefault(r["module"], []).append(r)
        for module in sorted(by_module):
            parts.append(f'<div class="card"><h2>{e(site)} <span class="tag">/</span> {e(module)} '
                         f'<span class="tag">run {e(run["run_id"])}</span></h2><table class="grid"><tr><th>Suite</th><th>Metric</th>'
                         f'<th>Rule</th><th style="text-align:right">Benchmark</th><th style="text-align:right">Current</th>'
                         f'<th></th><th>Verdict</th><th>Reason</th><th></th><th></th></tr>')
            for r in by_module[module]:
                v = verdicts.get((site, r["suite"], r["metric"]), {})
                cur = v.get("verdict", "")
                saved = (f'saved by {e(str(v.get("by", "")))} on {e(str(v.get("date", "")))}' if cur else "waiting for verdict")
                changed = ""
                if cur and isinstance(v.get("value_at_review"), (int, float)) and isinstance(r["value"], (int, float)) \
                        and abs(v["value_at_review"] - r["value"]) > 1e-4:
                    changed = f' <span class="warn">value was {fmt(v["value_at_review"])} when judged</span>'
                sel = "".join(f'<option value="{k}"{" selected" if k == cur else ""}>{t}</option>'
                              for k, t in (("", "not reviewed"), ("pass", "PASS"), ("fail", "FAIL")))
                parts.append(
                    f'<tr data-site="{e(site)}" data-suite="{e(r["suite"])}" data-metric="{e(r["metric"])}">'
                    f'<td title="{e(r["suite"])}">{e(r["suite"])}</td><td title="{e(r["reason_mark"])}">{e(r["metric"])}</td><td>{e(r["op"])}</td>'
                    f'<td class="num bm">{fmt(r["mark"])}</td><td class="num cur">{fmt(r["value"])}</td>'
                    f'<td>{bar(r["value"], r["mark"])}</td>'
                    f'<td><select class="verdict">{sel}</select></td>'
                    f'<td><input class="reason" value="{e(str(v.get("reason", "")))}" placeholder="Why, after comparing with the benchmark"></td>'
                    f'<td><button class="save" disabled>Save</button></td>'
                    f'<td class="state {"ok" if cur else "muted"}">{saved}{changed}</td></tr>')
            parts.append("</table></div>")
    return PAGE.replace("__BODY__", "".join(parts)).replace("__GRAFANA__", html.escape(grafana))


# ---------- server ----------

class Handler(BaseHTTPRequestHandler):
    gateway = "localhost:9091"
    grafana = "http://localhost:3001/d/parallax-model-quality"

    def log_message(self, fmt_, *args):
        sys.stderr.write("verdicts: " + fmt_ % args + "\n")

    def reply(self, code: int, body: str, kind: str = "application/json") -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            self.reply(200, render(f"Saved verdicts are published to the Pushgateway at {self.gateway}.", self.grafana),
                       "text/html")
        else:
            self.reply(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        # A custom header means another web site cannot post here from the browser.
        if self.headers.get("X-Parallax") != "1":
            return self.reply(403, json.dumps({"error": "forbidden"}))
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/api/verdict":
                return self.reply(200, json.dumps({"message": self.set_verdict(body)}))
            if self.path == "/api/source":
                return self.reply(200, json.dumps({"message": self.set_source(body)}))
            return self.reply(404, json.dumps({"error": "not found"}))
        except ValueError as ex:
            return self.reply(400, json.dumps({"error": str(ex)}))
        except Exception as ex:
            return self.reply(500, json.dumps({"error": f"{type(ex).__name__}: {ex}"}))

    def set_verdict(self, b: dict) -> str:
        site, suite, metric = (str(b.get(k) or "").strip() for k in ("site", "suite", "metric"))
        verdict, reason, by = str(b.get("verdict") or ""), str(b.get("reason") or "").strip(), str(b.get("by") or "").strip()
        sources = load_sources()
        if site not in sources:
            raise ValueError(f"unknown site {site}")
        _, rows = rows_for(site, sources[site])
        row = next((r for r in rows if r["suite"] == suite and r["metric"] == metric), None)
        if row is None:
            raise ValueError(f"{suite} / {metric} is not a gated metric of {site}")
        items = [v for v in eval_verdict.read() if (v["site"], v["suite"], v["metric"]) != (site, suite, metric)]
        if verdict:
            if verdict not in ("pass", "fail"):
                raise ValueError("verdict must be pass or fail")
            if not reason or not by:
                raise ValueError("a reason and your name are needed")
            items.append({"site": site, "suite": suite, "metric": metric, "verdict": verdict,
                          "value_at_review": row["value"], "reason": reason, "by": by, "date": date.today().isoformat()})
        eval_verdict.write(items)
        eval_publish.publish(sources[site], site, self.gateway)
        return (f"saved by {by} on {date.today().isoformat()}, dashboard updated" if verdict
                else "cleared, dashboard updated")

    def set_source(self, b: dict) -> str:
        site, path = str(b.get("site") or "").strip(), str(b.get("path") or "").strip()
        if path not in discover_reports():
            raise ValueError("unknown report file")
        eval_publish.publish(path, site, self.gateway)
        sources = load_sources()
        sources[site] = path
        save_sources(sources)
        return f"{site} now uses {path}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="Interface to listen on (default: this machine only)")
    ap.add_argument("--port", type=int, default=9092)
    ap.add_argument("--gateway", default="localhost:9091", help="Pushgateway address")
    ap.add_argument("--grafana", default="http://localhost:3001/d/parallax-model-quality", help="Dashboard link")
    a = ap.parse_args()
    Handler.gateway, Handler.grafana = a.gateway, a.grafana
    sources = load_sources()
    if sources and not SOURCES_FILE.exists():
        save_sources(sources)
    for site, path in sources.items():  # make sure the dashboard matches the files in use
        try:
            eval_publish.publish(path, site, a.gateway)
            print(f"published {site} from {path}")
        except Exception as ex:
            print(f"could not publish {site} from {path}: {ex}")
    print(f"Verdict page on http://localhost:{a.port}")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
