import { useState } from "react";
import { api, type RegistryIndex, type RegistryVersion } from "../../api";
import { Bar, isRatio } from "../../components/charts";
import { AsyncBlock, Empty, PageHeader } from "../../components/ui";
import { fmtNumber, humanize, useAsync } from "../../util";

interface Row extends RegistryVersion {
  version: string;
  isProduction: boolean;
}

interface Group {
  key: string;
  production: string | null;
  rows: Row[];
}

// Accepts Registry.list() (a dict keyed by "module/component") or a flat list of versions.
function normalise(data: RegistryIndex | unknown[]): Group[] {
  if (Array.isArray(data)) {
    const m = new Map<string, Group>();
    for (const raw of data as Record<string, unknown>[]) {
      const key = String(raw.key ?? `${raw.module ?? "unknown"}/${raw.component ?? "unknown"}`);
      const g = m.get(key) ?? { key, production: null, rows: [] };
      const row = { ...(raw as unknown as RegistryVersion), version: String(raw.version ?? ""), isProduction: raw.status === "production" };
      if (row.isProduction) g.production = row.version;
      g.rows.push(row);
      m.set(key, g);
    }
    return [...m.values()];
  }
  return Object.entries(data ?? {}).map(([key, e]) => ({
    key,
    production: e.production,
    rows: Object.entries(e.versions ?? {})
      .map(([version, v]) => ({ ...v, version, isProduction: e.production === version }))
      .sort((a, b) => String(b.imported_at).localeCompare(String(a.imported_at))),
  }));
}

// Flattens nested metrics such as {market1501: {rank1: 0.89}} into "market1501 rank1".
export function flatMetrics(m: Record<string, unknown> | null | undefined, prefix = ""): [string, unknown][] {
  const out: [string, unknown][] = [];
  for (const [k, v] of Object.entries(m ?? {})) {
    const name = prefix ? `${prefix} ${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v)) out.push(...flatMetrics(v as Record<string, unknown>, name));
    else out.push([name, v]);
  }
  return out;
}

function gateSummary(g: Record<string, unknown> | null): { label: string; cls: string } {
  if (!g) return { label: "Not run", cls: "gate-none" };
  const passed = g.passed ?? g.ok ?? g.pass;
  if (passed === true) return { label: "Passed", cls: "gate-pass" };
  if (passed === false) return { label: "Failed", cls: "gate-fail" };
  return { label: "Recorded", cls: "gate-none" };
}

function fmtImported(s: string): string {
  const d = new Date(s);
  return Number.isNaN(d.getTime()) ? s : d.toLocaleString(undefined, { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
}

// Runs the evaluation gate for a staged version; it is promoted only if every gating suite passes.
function GateButton({ groupKey, version, onDone }: { groupKey: string; version: string; onDone: () => void }) {
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const run = async () => {
    const [module, component] = groupKey.split("/");
    setBusy(true);
    setMsg("Gate running");
    try {
      let job = await api.gateStart(module, component, version);
      while (job.status === "running") {
        await new Promise((r) => setTimeout(r, 3000));
        job = await api.evalJob(job.job_id);
      }
      setMsg(job.error ?? (job.result?.promoted ? "Promoted" : `Not promoted: ${job.result?.status ?? "unknown"}`));
      onDone();
    } catch (e) {
      setMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <span className="gate-run">
      <button type="button" className="btn btn-small" onClick={run} disabled={busy}>
        Run gate
      </button>
      {msg ? <span className="row-sub">{msg}</span> : null}
    </span>
  );
}

export default function RegistryPage() {
  const state = useAsync(() => api.registry(), []);
  return (
    <div className="page">
      <PageHeader title="Model registry" sub="Every imported model bundle by module and component. Modules load the version marked production." />
      <AsyncBlock
        state={state}
        isEmpty={(d) => normalise(d).length === 0}
        empty={<Empty title="No bundles have been imported.">Import a bundle with the registry command line, then run the evaluation gate to promote it.</Empty>}
      >
        {(d) => {
          const groups = normalise(d);
          const versions = groups.reduce((n, g) => n + g.rows.length, 0);
          const withoutProduction = groups.filter((g) => !g.production).length;
          return (
          <div className="registry">
            <div className="admin-stats">
              <div className="admin-stat">
                <span className="admin-stat-value num">{groups.length}</span>
                <span className="admin-stat-label">Components registered</span>
              </div>
              <div className="admin-stat">
                <span className="admin-stat-value num">{versions}</span>
                <span className="admin-stat-label">Bundle versions imported</span>
              </div>
              <div className={`admin-stat${withoutProduction ? " tone-warn" : " tone-ok"}`}>
                <span className="admin-stat-value num">{groups.length - withoutProduction}</span>
                <span className="admin-stat-label">With a production version</span>
              </div>
            </div>
            {groups.map((g) => (
              <section key={g.key} className="panel">
                <div className="panel-title-row">
                  <h2 className="panel-title mono-title">{g.key}</h2>
                  {g.production ? (
                    <span className="muted small">Production: {g.production}</span>
                  ) : (
                    <span className="badge gate gate-none">No production version</span>
                  )}
                </div>
                <div className="table-wrap">
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Version</th>
                        <th>Status</th>
                        <th>Name</th>
                        <th>Imported</th>
                        <th>Key metrics</th>
                        <th>Gate</th>
                      </tr>
                    </thead>
                    <tbody>
                      {g.rows.map((r) => {
                        const gate = gateSummary(r.gate);
                        return (
                          <tr key={r.version} className={r.isProduction ? "row-prod" : undefined}>
                            <td className="mono nowrap">{r.version}</td>
                            <td>
                              <span className={`badge reg reg-${r.status}`}>{humanize(r.status)}</span>
                            </td>
                            <td>
                              {r.name}
                              {r.framework ? <span className="row-sub">{r.framework}</span> : null}
                              {r.note ? <span className="row-sub">{r.note}</span> : null}
                            </td>
                            <td className="num nowrap">{fmtImported(r.imported_at)}</td>
                            <td>
                              <div className="metric-list">
                                {flatMetrics(r.metrics)
                                  .slice(0, 6)
                                  .map(([k, v]) => (
                                    <span key={k} className="metric">
                                      <span className="muted">{k}</span>{" "}
                                      {isRatio(v) ? <Bar value={v} max={1} label={`${k}: ${fmtNumber(v, 3)}`} /> : null}
                                      <span className="num">{fmtNumber(v, 3)}</span>
                                    </span>
                                  ))}
                                {flatMetrics(r.metrics).length === 0 ? <span className="muted small">None reported</span> : null}
                              </div>
                            </td>
                            <td>
                              <span className={`gate ${gate.cls}`} title={r.gate ? JSON.stringify(r.gate) : "The evaluation gate has not run for this version."}>
                                {gate.label}
                              </span>
                              {!r.isProduction ? <GateButton groupKey={g.key} version={r.version} onDone={state.reload} /> : null}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </section>
            ))}
          </div>
          );
        }}
      </AsyncBlock>
    </div>
  );
}
