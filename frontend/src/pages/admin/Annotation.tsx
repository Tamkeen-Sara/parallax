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

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "Not enough items yet" : `${(v * 100).toFixed(1)} percent`);
const secs = (v: number | null | undefined) => (v === null || v === undefined ? "Not enough items yet" : `${v.toFixed(1)} s`);

function CreateStudy({ onCreated }: { onCreated: (id: string) => void }) {
  const [opts, setOpts] = useState<{ tasks: { name: string; awaiting: number }[]; annotators: string[] } | null>(null);
  const [tasks, setTasks] = useState<string[]>([]);
  const [annotators, setAnnotators] = useState<string[]>([]);
  const [size, setSize] = useState(80);
  const [double, setDouble] = useState(20);
  const [name, setName] = useState("study");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    annotate
      .studyOptions()
      .then(setOpts)
      .catch((e) => setErr(String(e.message ?? e)));
  }, []);

  const toggle = (list: string[], set: (v: string[]) => void, v: string) => set(list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const r = await annotate.createStudy({ tasks, annotators, size, double_fraction: double / 100, name });
      setMsg(`Study ${r.study_id} created for ${r.annotators.join(", ")}.`);
      onCreated(r.study_id);
    } catch (x) {
      setErr(x instanceof Error ? x.message : String(x));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="panel form-stack" onSubmit={submit} aria-label="Create a study">
      <h2 className="panel-title">Create a study</h2>
      <p className="muted small">
        A study takes items that are waiting for review, shares them out between the annotators you pick, and gives each person the evidence in a fixed mix of conditions. Items shared between two people are how agreement is measured.
      </p>
      {opts && opts.tasks.length === 0 ? <p className="muted">No task has items waiting for review yet. Run the annotation engine first (parallax annotate auto, or annotate run).</p> : null}
      <fieldset>
        <legend>Tasks (items waiting)</legend>
        {(opts?.tasks ?? []).map((t) => (
          <label key={t.name} className="check">
            <input type="checkbox" checked={tasks.includes(t.name)} onChange={() => toggle(tasks, setTasks, t.name)} /> {t.name.replace(/_/g, " ")} <span className="muted num">{t.awaiting}</span>
          </label>
        ))}
      </fieldset>
      <fieldset>
        <legend>Annotators</legend>
        {(opts?.annotators ?? []).map((a) => (
          <label key={a} className="check">
            <input type="checkbox" checked={annotators.includes(a)} onChange={() => toggle(annotators, setAnnotators, a)} /> <span className="mono">{a}</span>
          </label>
        ))}
        {opts && opts.annotators.length === 0 ? <p className="muted">No active annotator accounts yet. Approve one under Users.</p> : null}
      </fieldset>
      <div className="form-row">
        <label>
          <span>Items in the queue</span>
          <input type="number" min={1} max={5000} value={size} onChange={(e) => setSize(Number(e.target.value))} />
        </label>
        <label>
          <span>Shared with a second annotator (percent)</span>
          <input type="number" min={0} max={100} value={double} onChange={(e) => setDouble(Number(e.target.value))} />
        </label>
        <label>
          <span>Name</span>
          <input value={name} onChange={(e) => setName(e.target.value)} maxLength={60} />
        </label>
      </div>
      {annotators.length < 2 && double > 0 ? <p className="muted small">With one annotator nothing can be shared, so agreement cannot be measured. Pick two or more for that.</p> : null}
      {err ? <p className="form-error" role="alert">{err}</p> : null}
      {msg ? <p role="status">{msg}</p> : null}
      <button type="submit" className="btn btn-primary" disabled={busy || tasks.length === 0 || annotators.length === 0}>
        {busy ? "Creating" : "Create study"}
      </button>
    </form>
  );
}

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
      <CreateStudy
        onCreated={(id) => {
          annotate.studies().then((s) => {
            setStudies(s);
            setStudyId(id);
          });
        }}
      />
      {studies === null ? <p className="muted">Loading studies.</p> : null}
      {studies && studies.length === 0 ? <p className="muted">No study yet. Create one above.</p> : null}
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
                {dash.agreement.kappa === null ? `Needs items labelled by two people; ${dash.agreement.double_annotated} so far` : `${dash.agreement.kappa.toFixed(3)} on ${dash.agreement.double_annotated} doubled items`}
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
          {Object.keys(dash.per_condition).length ? (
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
          ) : (
            <p className="muted">No item of this study has been reviewed yet, so there is nothing to compare by condition.</p>
          )}
          <h2>By annotator</h2>
          {Object.keys(dash.per_annotator).length ? (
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
          ) : (
            <p className="muted">Nobody has reviewed an item of this study yet.</p>
          )}
        </>
      ) : studyId ? (
        <p className="muted">Loading the dashboard.</p>
      ) : null}
    </section>
  );
}
