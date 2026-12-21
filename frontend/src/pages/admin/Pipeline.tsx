import { useCallback, useEffect, useState } from "react";
import { pipeline, type CompanionRow, type PipelineJob, type PipelineOverview } from "../../api";
import { fmtDateTime } from "../../util";

// Admin screen for the pipeline tools that used to be command line only: run the automatic
// labelling pipeline on a site, send a clip to CVAT and bring the corrections back, and look at
// the companion prior. Jobs run on the server; this page starts them and follows their progress.

function JobLine({ job }: { job: PipelineJob }) {
  const seconds = Math.round((job.finished ?? Date.now() / 1000) - job.started);
  return (
    <li className={`job job-${job.status}`}>
      <div>
        <strong>{job.label}</strong> <span className="muted small mono">{job.job_id}</span>
      </div>
      <div className="small muted">
        {job.status === "running" ? "Running" : job.status === "done" ? "Finished" : "Failed"} after {seconds} s, started {fmtDateTime(job.started)} by {job.by}
      </div>
      {job.error ? <p className="form-error">{job.error}</p> : null}
      {job.result ? <pre className="job-result">{JSON.stringify(job.result, null, 2)}</pre> : null}
    </li>
  );
}

function useOverview() {
  const [ov, setOv] = useState<PipelineOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => {
    pipeline
      .overview()
      .then((o) => {
        setOv(o);
        setError(null);
      })
      .catch((e) => setError(String(e.message ?? e)));
  }, []);
  useEffect(() => {
    load();
  }, [load]);
  // Poll while any job runs.
  useEffect(() => {
    if (!ov?.jobs.some((j) => j.status === "running")) return;
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, [ov, load]);
  return { ov, error, load };
}

function AutoPanel({ ov, reload }: { ov: PipelineOverview; reload: () => void }) {
  const [site, setSite] = useState(ov.sites.includes(ov.current_site) ? ov.current_site : ov.sites[0] ?? "");
  const [startS, setStartS] = useState("0");
  const [endS, setEndS] = useState("60");
  const [maxFrames, setMaxFrames] = useState("");
  const [fps, setFps] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    try {
      await pipeline.runAuto({ site, start_s: startS, end_s: endS, max_frames: maxFrames, sample_fps: fps });
      reload();
    } catch (x) {
      setErr(x instanceof Error ? x.message : String(x));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="panel form-stack" onSubmit={submit} aria-label="Run the automatic labelling pipeline">
      <h2 className="panel-title">Automatic labelling run</h2>
      <p className="muted small">
        Runs perception, identities, Event Records, proposers, judge and the review queue on the footage of a site, and writes every label type with a manifest.
        Boxes, tracks and poses are marked auto. Everything a person must decide is marked proposed. Steps that need a model that is not available are listed as skipped.
      </p>
      <div className="form-row">
        <label>
          <span>Site file</span>
          <select value={site} onChange={(e) => setSite(e.target.value)}>
            {ov.sites.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>From (seconds into each video)</span>
          <input value={startS} onChange={(e) => setStartS(e.target.value)} inputMode="decimal" />
        </label>
        <label>
          <span>To (seconds, empty for the end)</span>
          <input value={endS} onChange={(e) => setEndS(e.target.value)} inputMode="decimal" />
        </label>
        <label>
          <span>Most frames per video (optional)</span>
          <input value={maxFrames} onChange={(e) => setMaxFrames(e.target.value)} inputMode="numeric" />
        </label>
        <label>
          <span>Sampled frames per second (optional)</span>
          <input value={fps} onChange={(e) => setFps(e.target.value)} inputMode="decimal" />
        </label>
      </div>
      {err ? (
        <p className="form-error" role="alert">
          {err}
        </p>
      ) : null}
      <button type="submit" className="btn btn-primary" disabled={busy || !site}>
        {busy ? "Starting" : "Start the run"}
      </button>
    </form>
  );
}

// CVAT panel is hidden for now (team decision, 2026-12-22); the backend route and api.ts
// client (pipeline.cvatClips, cvatPush, cvatPull) are unchanged, so it can come back by
// restoring this component and its render call in PipelinePage below.

function CompanionPanel({ ov, reload }: { ov: PipelineOverview; reload: () => void }) {
  const [rows, setRows] = useState<CompanionRow[]>([]);
  const [note, setNote] = useState("");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    pipeline
      .companions()
      .then((c) => {
        setRows(c.rows);
        setNote(c.note);
      })
      .catch((e) => setErr(String(e.message ?? e)));
  }, [ov.companion.enabled, ov.companion.edges]);

  async function toggle() {
    try {
      await pipeline.setCompanion(!ov.companion.enabled);
      reload();
    } catch (x) {
      setErr(x instanceof Error ? x.message : String(x));
    }
  }

  return (
    <section className="panel form-stack" aria-label="Companion prior">
      <h2 className="panel-title">Companion prior</h2>
      <p className="muted small">
        If two identities are repeatedly seen walking together on different days, then when one of them cannot be recognised (a bad view, a changed outfit, blur) the other is
        a hint about who it might be. The hint is small and bounded, it never creates an identity, and a verdict that depends on it is marked and trusted less.
      </p>
      <p>
        Status: <strong>{ov.companion.enabled ? "on" : "off"}</strong>. Edges recorded: <span className="num">{ov.companion.edges}</span>. An edge needs{" "}
        <span className="num">{ov.companion.min_days}</span> different days before it counts.
      </p>
      <p className="muted small">
        The switch applies until the server restarts. To keep it, set <span className="mono">reid.companion_prior: true</span> in the site file. Agree it with your supervisor
        before using it on campus data.
      </p>
      <button type="button" className="btn" onClick={() => void toggle()}>
        {ov.companion.enabled ? "Turn the companion prior off" : "Turn the companion prior on"}
      </button>
      {err ? (
        <p className="form-error" role="alert">
          {err}
        </p>
      ) : null}
      <h3>Recorded edges</h3>
      <p className="muted small">{note}</p>
      {rows.length === 0 ? <p className="muted">No edges yet. They appear once identities have walked together.</p> : null}
      {rows.length > 0 ? (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Identity</th>
                <th>Identity</th>
                <th className="col-num">Days together</th>
                <th className="col-num">Seconds together</th>
                <th>Counts</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={`${r.a}|${r.b}`}>
                  <td className="mono">{r.a}</td>
                  <td className="mono">{r.b}</td>
                  <td className="col-num num">{r.days}</td>
                  <td className="col-num num">{r.seconds}</td>
                  <td>{r.counts ? "yes" : "not yet"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  );
}

export default function PipelinePage() {
  const { ov, error, load } = useOverview();
  return (
    <section className="section">
      <h1>Pipeline tools</h1>
      <p className="muted">Run the automatic labelling pipeline and review the companion prior. Everything here is written to the event log.</p>
      {error ? <p className="form-error">{error}</p> : null}
      {!ov && !error ? <p className="muted">Loading.</p> : null}
      {ov ? (
        <>
          <AutoPanel ov={ov} reload={load} />
          <CompanionPanel ov={ov} reload={load} />
          <section className="panel">
            <h2 className="panel-title">Jobs</h2>
            {ov.jobs.length === 0 ? <p className="muted">No job has been started since the server began.</p> : null}
            <ul className="plain-list">
              {ov.jobs.map((j) => (
                <JobLine key={j.job_id} job={j} />
              ))}
            </ul>
          </section>
        </>
      ) : null}
    </section>
  );
}
