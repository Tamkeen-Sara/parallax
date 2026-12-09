import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type EvalJob, type EvalRun, type EvalSuiteResult } from "../../api";
import { AsyncBlock, Empty, PageHeader } from "../../components/ui";
import { fmtDateTime, fmtNumber, useAsync } from "../../util";

// The evaluation runner stores a run as { results: [{ suite, status, metrics, pass_marks,
// regressions, reason, ... }], summary, started_at }. Older records used { suites } instead.
interface StoredResult {
  suite: string;
  status?: string;
  module?: string;
  component?: string | null;
  gate?: boolean;
  metrics?: Record<string, number>;
  pass_marks?: Record<string, string>;
  reason?: string;
  regressions?: { metric: string; baseline: number; value: number }[];
  baseline_run?: string | null;
}

export function suitesOf(run: EvalRun): EvalSuiteResult[] {
  const results = run.results as StoredResult[] | undefined;
  if (Array.isArray(results)) {
    return results.map((r) => ({
      name: r.suite,
      module: r.module,
      component: r.component ?? undefined,
      gate: r.gate,
      metrics: r.metrics ?? {},
      pass_marks: r.pass_marks,
      passed: r.status === "pass" ? true : r.status === "fail" ? false : undefined,
      status: r.status,
      reason: r.reason,
      regression: r.regressions?.length ? Object.fromEntries(r.regressions.map((g) => [g.metric, g.value - g.baseline])) : null,
    }));
  }
  const s = run.suites;
  if (Array.isArray(s)) return s;
  return Object.entries(s ?? {}).map(([name, v]) => ({ ...v, name: v.name ?? name }));
}

function stamp(run: EvalRun): number | null {
  if (typeof run.ts === "number") return run.ts;
  for (const v of [run.started_at, run.created_at]) {
    if (typeof v === "number") return v;
    if (typeof v === "string") {
      const t = new Date(v).getTime();
      if (!Number.isNaN(t)) return t / 1000;
    }
  }
  return null;
}

function runTime(run: EvalRun): string {
  const t = stamp(run);
  return t === null ? "Time not recorded" : fmtDateTime(t);
}

function sortKey(run: EvalRun): number {
  return stamp(run) ?? 0;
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
  const summary = run.summary as { status?: string } | undefined;
  if (summary?.status === "pass") return true;
  if (summary?.status === "fail") return false;
  const r = suitesOf(run).map(suitePassed);
  if (r.length === 0 || r.some((x) => x === null)) return null;
  return r.every(Boolean);
}

function PassBadge({ passed }: { passed: boolean | null }) {
  if (passed === null) return <span className="gate gate-none">No verdict</span>;
  return <span className={`gate ${passed ? "gate-pass" : "gate-fail"}`}>{passed ? "Pass" : "Fail"}</span>;
}

// Starts evaluation runs from the browser and follows them until they finish. Retrieval suites
// score thousands of images on the server, so they can take several minutes.
function RunPanel({ onFinished }: { onFinished: (runId?: string) => void }) {
  const suites = useAsync(() => api.evalSuites(), []);
  const jobs = useAsync(() => api.evalJobs(), [], 3000);
  const [picked, setPicked] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const seen = useRef<Set<string>>(new Set());
  const running = (jobs.data ?? []).find((j) => j.status === "running");

  useEffect(() => {
    for (const j of jobs.data ?? []) {
      if (j.status !== "running" && !seen.current.has(j.job_id)) {
        seen.current.add(j.job_id);
        if (j.kind === "eval" && Date.now() / 1000 - (j.finished ?? 0) < 10) onFinished(j.result?.run_id);
      }
    }
  }, [jobs.data, onFinished]);

  const start = async (names: string[]) => {
    setError(null);
    try {
      await api.evalStart(names);
      jobs.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  const toggle = (name: string) => setPicked((p) => (p.includes(name) ? p.filter((x) => x !== name) : [...p, name]));

  return (
    <section className="panel eval-launch">
      <div className="panel-title-row">
        <h3 className="panel-title">Run an evaluation</h3>
        <span className="muted small">Choose suites, or run them all. Suites whose data is not on this machine are skipped.</span>
      </div>
      <div className="eval-suite-picks">
        {(suites.data ?? []).map((s) => (
          <label key={s.name} className="eval-suite-pick" title={s.description}>
            <input type="checkbox" checked={picked.includes(s.name)} onChange={() => toggle(s.name)} disabled={!!running} />
            <span>{s.name}</span>
            {s.gate ? <span className="gate gate-none">gates</span> : null}
          </label>
        ))}
      </div>
      <div className="eval-launch-actions">
        <button type="button" className="btn btn-primary" disabled={!!running || picked.length === 0} onClick={() => start(picked)}>
          Run {picked.length || ""} selected
        </button>
        <button type="button" className="btn" disabled={!!running} onClick={() => start([])}>
          Run all suites
        </button>
        {running ? <span className="muted small">Running {running.label}, started {fmtDateTime(running.started)}.</span> : null}
        {error ? <span className="delta-down small">{error}</span> : null}
      </div>
      <JobList jobs={(jobs.data ?? []).slice(0, 5)} />
    </section>
  );
}

function JobList({ jobs }: { jobs: EvalJob[] }) {
  if (jobs.length === 0) return null;
  return (
    <ul className="eval-jobs small">
      {jobs.map((j) => (
        <li key={j.job_id}>
          <span className={`gate ${j.status === "done" ? "gate-pass" : j.status === "error" ? "gate-fail" : "gate-none"}`}>
            {j.status === "running" ? "Running" : j.status === "done" ? "Finished" : "Error"}
          </span>{" "}
          {j.label}
          {j.result?.run_id ? (
            <>
              {" "}
              <Link to={`/admin/evaluation/${encodeURIComponent(j.result.run_id)}`}>{j.result.run_id}</Link>
              {j.result.summary ? ` (${j.result.summary.pass} pass, ${j.result.summary.fail} fail, ${j.result.summary.skipped} skipped)` : ""}
            </>
          ) : null}
          {j.kind === "gate" && j.result ? ` ${j.result.promoted ? "promoted" : `not promoted (${j.result.status})`}` : null}
          {j.error ? <span className="delta-down"> {j.error}</span> : null}
        </li>
      ))}
    </ul>
  );
}

export default function EvalPage() {
  const { runId } = useParams();
  const navigate = useNavigate();
  const runs = useAsync(() => api.evalRuns(), []);
  const sorted = [...(runs.data ?? [])].sort((a, b) => sortKey(b) - sortKey(a));
  const selected = runId ?? sorted[0]?.run_id;
  const { reload } = runs;
  const [onFinished] = useState(() => (id?: string) => {
    reload();
    if (id) navigate(`/admin/evaluation/${encodeURIComponent(id)}`);
  });

  return (
    <div className="page">
      <PageHeader title="Evaluation" sub="Each run scores a bundle against the suites in configs/suites and compares it with the pinned production version." />
      <RunPanel onFinished={onFinished} />
      <AsyncBlock state={runs} empty={<Empty title="No evaluation runs yet.">Start a run above; its report appears here.</Empty>}>
        {() => (
          <div className="eval">
            <nav className="eval-runs" aria-label="Evaluation runs">
              {sorted.map((r) => (
                <Link key={r.run_id} to={`/admin/evaluation/${encodeURIComponent(r.run_id)}`} className={`eval-run${r.run_id === selected ? " active" : ""}`}>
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
                {run.trigger ? <span className="muted small">Started by {String(run.trigger)}</span> : null}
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
                      {s.status === "skipped" || s.status === "error" ? (
                        <span className={`gate ${s.status === "error" ? "gate-fail" : "gate-none"}`}>{s.status === "error" ? "Error" : "Skipped"}</span>
                      ) : (
                        <PassBadge passed={suitePassed(s)} />
                      )}
                    </div>
                    {s.reason ? <p className="muted small">{String(s.reason)}</p> : null}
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
