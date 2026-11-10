import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { annotate, type StudySummary } from "../../api";
import { useSession } from "../../session";

type Dash = {
  assigned: number;
  done: number;
  backlog: number;
  per_annotator: Record<string, { done: number; of: number; gold_accuracy: number | null; median_seconds: number | null }>;
  per_condition: Record<string, { done: number; median_seconds: number | null; action_rates: Record<string, number>; gold_accuracy: number | null }>;
  agreement: { double_annotated: number; kappa: number | null };
  open_disagreements: number;
  auto_accepted_share: number;
};

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : `${(v * 100).toFixed(1)} percent`);
const secs = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : `${v.toFixed(1)} s`);

export default function AnnotationAdminPage() {
  const { hasRole, session } = useSession();
  const [studies, setStudies] = useState<StudySummary[] | null>(null);
  const [studyId, setStudyId] = useState("");
  const [dash, setDash] = useState<Dash | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [exported, setExported] = useState<string | null>(null);

  useEffect(() => {
    if (!hasRole("admin")) return;
    annotate
      .studies()
      .then((s) => {
        setStudies(s);
        if (s[0]) setStudyId(s[0].study_id);
      })
      .catch((e) => setError(String(e.message ?? e)));
  }, [hasRole]);

  useEffect(() => {
    if (!studyId) return;
    setDash(null);
    annotate
      .dashboard(studyId)
      .then((d) => setDash(d as unknown as Dash))
      .catch((e) => setError(String(e.message ?? e)));
  }, [studyId]);

  if (!session) {
    return (
      <section className="section">
        <h1>Annotation study</h1>
        <p className="muted">
          The study dashboard is for administrators. <Link to="/signin">Sign in</Link> with an admin account.
        </p>
      </section>
    );
  }
  if (!hasRole("admin")) {
    return (
      <section className="section">
        <h1>Annotation study</h1>
        <p className="muted">Your account does not have the admin role. Ask an administrator for access.</p>
      </section>
    );
  }

  return (
    <section className="section">
      <h1>Annotation study</h1>
      <p className="muted">
        Progress, time per item and agreement for each study. Numbers from simulated reviews test the pipeline and are not study
        results.
      </p>
      {error ? <p className="form-error">{error}</p> : null}
      {studies === null ? <p className="muted">Loading studies.</p> : null}
      {studies && studies.length === 0 ? (
        <p className="muted">No study yet. Build a queue with parallax data queue, then create one with parallax annotate study.</p>
      ) : null}
      {studies && studies.length > 0 ? (
        <div className="toolbar">
          <label className="topbar-field">
            <span className="topbar-label">Study</span>
            <select value={studyId} onChange={(e) => setStudyId(e.target.value)}>
              {studies.map((s) => (
                <option key={s.study_id} value={s.study_id}>
                  {s.study_id} ({s.tasks.join(", ")})
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            className="btn"
            onClick={() => annotate.exportCsv(studyId).then((r) => setExported(r.file)).catch((e) => setError(String(e.message ?? e)))}
          >
            Export study table
          </button>
          {exported ? (
            <span className="muted">
              Saved to <span className="mono">{exported}</span>. It holds no frames and no names.
            </span>
          ) : null}
        </div>
      ) : null}
      {dash ? (
        <>
          <dl className="facts">
            <div>
              <dt>Done</dt>
              <dd className="num">
                {dash.done} of {dash.assigned}
              </dd>
            </div>
            <div>
              <dt>Backlog</dt>
              <dd className="num">{dash.backlog}</dd>
            </div>
            <div>
              <dt>Agreement (kappa)</dt>
              <dd className="num">
                {dash.agreement.kappa === null ? "n/a" : dash.agreement.kappa.toFixed(3)} on {dash.agreement.double_annotated} doubled items
              </dd>
            </div>
            <div>
              <dt>Open disagreements</dt>
              <dd className="num">{dash.open_disagreements}</dd>
            </div>
            <div>
              <dt>Skipped by auto accept</dt>
              <dd className="num">{pct(dash.auto_accepted_share)}</dd>
            </div>
          </dl>
          <h2>By condition</h2>
          <table className="table">
            <thead>
              <tr>
                <th>Condition</th>
                <th>Done</th>
                <th>Median time</th>
                <th>Accepted</th>
                <th>Edited</th>
                <th>Rejected</th>
                <th>Gold accuracy</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(dash.per_condition).map(([c, v]) => (
                <tr key={c}>
                  <td>
                    {c} {c === "A" ? "(manual)" : c === "B" ? "(proposal shown)" : "(proposal and judge)"}
                  </td>
                  <td className="num">{v.done}</td>
                  <td className="num">{secs(v.median_seconds)}</td>
                  <td className="num">{pct(v.action_rates.accepted)}</td>
                  <td className="num">{pct(v.action_rates.edited)}</td>
                  <td className="num">{pct(v.action_rates.rejected)}</td>
                  <td className="num">{pct(v.gold_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h2>By annotator</h2>
          <table className="table">
            <thead>
              <tr>
                <th>Annotator</th>
                <th>Done</th>
                <th>Median time</th>
                <th>Gold accuracy</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(dash.per_annotator).map(([a, v]) => (
                <tr key={a}>
                  <td className="mono">{a}</td>
                  <td className="num">
                    {v.done} of {v.of}
                  </td>
                  <td className="num">{secs(v.median_seconds)}</td>
                  <td className="num">{pct(v.gold_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ) : studyId ? (
        <p className="muted">Loading the dashboard.</p>
      ) : null}
    </section>
  );
}
