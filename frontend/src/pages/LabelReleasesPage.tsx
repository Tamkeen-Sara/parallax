import { useState } from "react";
import { Link } from "react-router-dom";
import { api, type LabelRelease } from "../api";
import { Empty, ErrorNote, Loading, PageHeader } from "../components/ui";
import { humanize, useAsync } from "../util";

// Label, releases (/label/releases): the frozen label releases of the site (Phase A P4). Each
// release is a content hash of its sources, decisions, clips and labels, written by
// `parallax data run`; campus training is gated on one. The list shows what each release holds,
// whether its sources allow redistribution, and the registered models trained on it. Opening one
// shows the datasheet it wrote. Site administrators and administrators only.

function Counts({ r }: { r: LabelRelease }) {
  const c = r.counts;
  const splits = Object.entries(c.splits ?? {});
  return (
    <span className="small">
      {c.clips ?? 0} clips from {c.admitted ?? 0} admitted sources
      {c.refused ? `, ${c.refused} refused` : ""}
      {splits.length ? `; ${splits.map(([k, n]) => `${k} ${n}`).join(", ")}` : ""}
    </span>
  );
}

function Datasheet({ id }: { id: string }) {
  const one = useAsync(() => api.labelRelease(id), [id]);
  if (one.error) return <ErrorNote message={one.error} onRetry={one.reload} />;
  if (!one.data) return <Loading />;
  const sheet = one.data.datasheet;
  if (!sheet) return <p className="muted small">This release has no datasheet beside its files on this machine.</p>;
  return (
    <dl className="rel-sheet small">
      {Object.entries(sheet)
        .filter(([k]) => k !== "release_id")
        .map(([k, v]) => (
          <div key={k}>
            <dt>{humanize(k)}</dt>
            <dd>{typeof v === "string" || typeof v === "number" || typeof v === "boolean" ? String(v) : <pre>{JSON.stringify(v, null, 2)}</pre>}</dd>
          </div>
        ))}
    </dl>
  );
}

export default function LabelReleasesPage() {
  const list = useAsync(() => api.labelReleases(), []);
  const [open, setOpen] = useState<string | null>(null);
  const rows = list.data?.releases ?? [];
  return (
    <div className="page">
      <PageHeader
        title="Releases"
        sub="Frozen label releases: what each one holds, whether its sources may be shared, and the models trained on it. A release id is a content hash, so the same labels always give the same id."
      />
      {list.error ? (
        <ErrorNote message={list.error} onRetry={list.reload} />
      ) : !list.data ? (
        <Loading />
      ) : rows.length === 0 ? (
        <Empty title="No release yet on this site">
          A release is written by <code>parallax data run --manifest &lt;manifest&gt;</code> after review. Training on campus data waits for one.
        </Empty>
      ) : (
        <ol className="rel-list">
          {rows.map((r) => (
            <li key={r.release_id} className="panel rel-item">
              <div className="rel-head">
                <div>
                  <h2>{r.name || r.release_id}</h2>
                  <p className="muted small">{r.purpose}</p>
                </div>
                <span className={r.working ? "rel-tag working" : "rel-tag"}>{r.working ? "In progress" : "Frozen"}</span>
              </div>
              <p className="small">
                <code>{r.release_id}</code>
              </p>
              <Counts r={r} />
              <p className="small">
                {r.allows_public_release === null || r.allows_public_release === undefined
                  ? "Redistribution not recorded."
                  : r.allows_public_release
                    ? "Every source allows a public release."
                    : "Some sources do not allow redistribution; keep this release private."}
              </p>
              <div className="small">
                <strong>Models trained on it:</strong>{" "}
                {r.models.length ? (
                  r.models.map((m) => (
                    <span key={`${m.key}@${m.version}`} className="rel-model">
                      {m.key} {m.version}
                      {m.production ? " (in production)" : ""}
                    </span>
                  ))
                ) : (
                  <span className="muted">{r.models_note}</span>
                )}
              </div>
              {r.working ? null : (
                <button type="button" className="btn btn-small btn-quiet" aria-expanded={open === r.release_id} onClick={() => setOpen(open === r.release_id ? null : r.release_id)}>
                  {open === r.release_id ? "Hide the datasheet" : "Show the datasheet"}
                </button>
              )}
              {open === r.release_id ? <Datasheet id={r.release_id} /> : null}
            </li>
          ))}
        </ol>
      )}
      <p className="small muted">
        The models themselves, with their metrics, are under <Link to="/admin/models">Models</Link>.
      </p>
    </div>
  );
}
