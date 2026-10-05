import { Link, useParams } from "react-router-dom";
import { api, type EvalRun, type EvalSuiteResult } from "../../api";
import { AsyncBlock, Empty, PageHeader } from "../../components/ui";
import { fmtDateTime, fmtNumber, useAsync } from "../../util";

export function suitesOf(run: EvalRun): EvalSuiteResult[] {
  const s = run.suites;
  if (Array.isArray(s)) return s;
  return Object.entries(s ?? {}).map(([name, v]) => ({ ...v, name: v.name ?? name }));
}

function runTime(run: EvalRun): string {
  if (typeof run.ts === "number") return fmtDateTime(run.ts);
  if (typeof run.created_at === "number") return fmtDateTime(run.created_at);
  if (typeof run.created_at === "string") {
    const d = new Date(run.created_at);
    if (!Number.isNaN(d.getTime())) return fmtDateTime(d.getTime() / 1000);
  }
  return "Time not recorded";
}

function sortKey(run: EvalRun): number {
  if (typeof run.ts === "number") return run.ts;
  if (typeof run.created_at === "number") return run.created_at;
  if (typeof run.created_at === "string") return new Date(run.created_at).getTime() / 1000 || 0;
  return 0;
}

// Evaluates a pass mark such as ">=0.80" against a value.
export function checkMark(value: unknown, mark: string | undefined): boolean | null {
  if (!mark || typeof value !== "number") return null;
  const m = String(mark).trim().match(/^(>=|<=|==|>|<)?\s*(-?[\d.]+)$/);
  if (!m) return null;
  const t = parseFloat(m[2]);
  switch (m[1] ?? ">=") {
    case ">=":
      return value >= t;
    case "<=":
      return value <= t;
    case ">":
      return value > t;
    case "<":
      return value < t;
    default:
      return value === t;
  }
}

function prettyMark(mark: string): string {
  return String(mark).replace(">=", "\u2265 ").replace("<=", "\u2264 ").replace(/^([<>])(?=\d)/, "$1 ");
}

function suitePassed(s: EvalSuiteResult): boolean | null {
  if (typeof s.passed === "boolean") return s.passed;
  const checks = Object.entries(s.pass_marks ?? {}).map(([k, mark]) => checkMark(s.metrics?.[k], mark));
  if (checks.length === 0 || checks.some((c) => c === null)) return null;
  return checks.every(Boolean);
}

function runPassed(run: EvalRun): boolean | null {
  if (typeof run.passed === "boolean") return run.passed;
  const r = suitesOf(run).map(suitePassed);
  if (r.length === 0 || r.some((x) => x === null)) return null;
  return r.every(Boolean);
}

function PassBadge({ passed }: { passed: boolean | null }) {
  if (passed === null) return <span className="gate gate-none">No verdict</span>;
  return <span className={`gate ${passed ? "gate-pass" : "gate-fail"}`}>{passed ? "Pass" : "Fail"}</span>;
}

export default function EvalPage() {
  const { runId } = useParams();
  const runs = useAsync(() => api.evalRuns(), []);
  const sorted = [...(runs.data ?? [])].sort((a, b) => sortKey(b) - sortKey(a));
  const selected = runId ?? sorted[0]?.run_id;

  return (
    <div className="page">
      <PageHeader title="Evaluation" sub="Each run scores a bundle against the suites in configs/suites and compares it with the pinned production version." />
      <AsyncBlock state={runs} empty={<Empty title="No evaluation runs yet.">Run the evaluation command to score a bundle; its report appears here.</Empty>}>
        {() => (
          <div className="eval">
            <nav className="eval-runs" aria-label="Evaluation runs">
              {sorted.map((r) => (
                <Link key={r.run_id} to={`/admin/eval/${encodeURIComponent(r.run_id)}`} className={`eval-run${r.run_id === selected ? " active" : ""}`}>
                  <span className="eval-run-top">
                    <span className="mono">{r.run_id}</span>
                    <PassBadge passed={runPassed(r)} />
                  </span>
                  <span className="small muted">
                    {[r.module && r.component ? `${r.module}/${r.component}` : r.module, r.version].filter(Boolean).join(", ") || `${suitesOf(r).length} suites`}
                  </span>
                  <span className="small muted num">{runTime(r)}</span>
                </Link>
              ))}
            </nav>
            {selected ? <RunDetail runId={selected} /> : null}
          </div>
        )}
      </AsyncBlock>
    </div>
  );
}

function RunDetail({ runId }: { runId: string }) {
  const state = useAsync(() => api.evalRun(runId), [runId]);
  return (
    <div className="eval-detail">
      <AsyncBlock state={state} empty={<Empty title="This run was not found." />} isEmpty={(r) => !r}>
        {(run) => {
          const suites = suitesOf(run);
          return (
            <>
              <div className="eval-detail-head">
                <h2 className="mono-title">{run.run_id}</h2>
                <PassBadge passed={runPassed(run)} />
                <span className="muted small num">{runTime(run)}</span>
                {run.bundle ? <span className="muted small">Bundle {String(run.bundle)}</span> : null}
              </div>
              {suites.length === 0 ? (
                <Empty title="This run has no suite results." />
              ) : (
                suites.map((s) => (
                  <section key={s.name} className="panel suite">
                    <div className="panel-title-row">
                      <h3 className="panel-title">{s.name}</h3>
                      <span className="muted small">
                        {s.module && s.component ? `${s.module}/${s.component}` : ""}
                        {s.gate === false ? ", informational, does not gate promotion" : s.gate ? ", gates promotion" : ""}
                      </span>
                      <PassBadge passed={suitePassed(s)} />
                    </div>
                    <table className="table">
                      <thead>
                        <tr>
                          <th>Metric</th>
                          <th className="col-num">Value</th>
                          <th className="col-num">Pass mark</th>
                          <th>Result</th>
                          <th className="col-num">Change vs pinned{s.pinned_version ? ` ${s.pinned_version}` : ""}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(s.metrics ?? {}).map(([k, v]) => {
                          const ok = checkMark(v, s.pass_marks?.[k]);
                          const delta = s.regression?.[k];
                          return (
                            <tr key={k}>
                              <td>{k}</td>
                              <td className="col-num num">{fmtNumber(v, 4)}</td>
                              <td className="col-num num">{s.pass_marks?.[k] ? prettyMark(s.pass_marks[k]) : <span className="muted">None</span>}</td>
                              <td>{ok === null ? <span className="muted small">Not gated</span> : <span className={`gate ${ok ? "gate-pass" : "gate-fail"}`}>{ok ? "Pass" : "Fail"}</span>}</td>
                              <td className={`col-num num ${typeof delta === "number" ? (delta < 0 ? "delta-down" : delta > 0 ? "delta-up" : "") : ""}`}>
                                {typeof delta === "number" ? `${delta > 0 ? "+" : ""}${delta.toFixed(4)}` : <span className="muted">No pinned version</span>}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </section>
                ))
              )}
            </>
          );
        }}
      </AsyncBlock>
    </div>
  );
}
