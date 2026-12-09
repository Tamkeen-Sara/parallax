import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { annotate, type StudySummary } from "../api";
import { Reveal } from "../motion";
import { useSession } from "../session";
import { AreaLanding } from "./AreaLanding";

// The Label area opens here. An annotator sees their studies, how far along they are, and a way
// straight in; a site administrator or adjudicator sees the area's screens and summary.
export default function LabelLanding() {
  const { isRole } = useSession();
  return <AreaLanding area="label">{isRole("annotator") ? <MyWork /> : null}</AreaLanding>;
}

function MyWork() {
  const { session } = useSession();
  const [studies, setStudies] = useState<StudySummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    annotate
      .studies()
      .then(setStudies)
      .catch((e) => setError(String(e.message ?? e)));
  }, []);

  return (
    <section className="my-work" aria-label="My work">
      <h2>Hello, {session?.pseudonym}</h2>
      <p className="muted">Your assigned studies. Each item is timed while you work on it; pauses over a minute are not counted.</p>
      {error ? <p className="form-error">{error} Reload the page to try again.</p> : null}
      {studies === null && !error ? (
        <div className="skeleton-list">
          <div className="skeleton" />
          <div className="skeleton" />
        </div>
      ) : null}
      {studies && studies.length === 0 ? (
        <div className="empty-state">
          <h3>Nothing assigned yet</h3>
          <p className="muted">An administrator assigns studies. They appear here as soon as you are added to one.</p>
        </div>
      ) : null}
      <div className="card-grid">
        {(studies ?? []).map((s, i) => {
          const done = s.done ?? 0;
          const pct = s.items ? Math.round((done / s.items) * 100) : 0;
          return (
            <Reveal key={s.study_id} as="article" className="study-card" delay={i * 70}>
              <span className="feature-tag">{s.tasks.join(", ").replace(/_/g, " ")}</span>
              <h2>
                {done} of {s.items} reviewed
              </h2>
              <div className="progress" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} aria-label="Progress">
                <span style={{ width: `${pct}%` }} />
              </div>
              <p className="muted mono">{s.study_id}</p>
              <Link to={`/label/review?study=${encodeURIComponent(s.study_id)}`} className="btn btn-primary">
                {done === 0 ? "Start reviewing" : done >= s.items ? "Review finished" : "Continue reviewing"}
              </Link>
            </Reveal>
          );
        })}
      </div>
      <div className="tips">
        <h3>Keys</h3>
        <p className="muted">
          Up and Down choose, and Enter confirms and opens the next item. The machine's proposal starts highlighted, so Enter alone accepts it. Left and Right step through the footage and Space plays it. The mouse and the Tab key do the same jobs.
        </p>
      </div>
    </section>
  );
}
