import { useState } from "react";
import { api, type KaggleRun } from "../../api";
import { AsyncBlock, Empty, KeyValue, PageHeader } from "../../components/ui";
import { useAsync } from "../../util";

// Admin, data and jobs (/admin/data): the data behind the current site (recordings on disk, the
// perception cache, what the store holds) and every Kaggle run the project has recorded, with its
// status. Read only. Kaggle runs carry public data only; campus data never leaves the lab, and on a
// campus site no recording or cache name is shown.

const STATUS_TEXT: Record<string, string> = {
  complete: "Complete",
  running: "Running",
  queued: "Queued",
  failed: "Failed",
  error: "Failed",
  cancelled: "Cancelled",
};

function bytes(n: number | null | undefined): string {
  if (n === null || n === undefined) return "";
  const units = ["bytes", "KB", "MB", "GB", "TB"];
  let v = n;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${i === 0 ? v : v.toFixed(1)} ${units[i]}`;
}

/** A wall clock time, in the viewer's own time zone: these are when jobs ran, not footage times. */
function when(ts: number | null): string {
  if (!ts) return "";
  return new Date(ts * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

function statusClass(s: string | null): string {
  if (s === "complete") return "job-ok";
  if (s === "failed" || s === "error") return "job-failed";
  return "job-active";
}

function Runs({ runs }: { runs: KaggleRun[] }) {
  const [filter, setFilter] = useState("all");
  const shown = runs.filter((r) => filter === "all" || (filter === "failed" ? statusClass(r.status) === "job-failed" : r.status === filter));
  return (
    <section className="panel" aria-labelledby="kaggle-runs">
      <div className="panel-title-row">
        <h2 className="panel-title" id="kaggle-runs">
          Kaggle runs
        </h2>
        <label className="small">
          Show{" "}
          <select value={filter} onChange={(e) => setFilter(e.target.value)}>
            <option value="all">every run ({runs.length})</option>
            <option value="complete">complete</option>
            <option value="running">running</option>
            <option value="failed">failed</option>
          </select>
        </label>
      </div>
      <p className="small">
        Training, perception caches and site replays of public data run on Kaggle; each run is recorded with the code commit it used. A failed run keeps its log in
        its folder under runs/kaggle.
      </p>
      {shown.length === 0 ? (
        <Empty title="No run matches." />
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Status</th>
                <th>Started</th>
                <th>Hardware</th>
                <th>Code</th>
                <th>Inputs</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => (
                <tr key={r.name}>
                  <td>
                    <span className="mono">{r.name}</span>
                    {r.error ? <div className="muted small job-error">{r.error}</div> : null}
                  </td>
                  <td>
                    <span className={`job-status ${statusClass(r.status)}`}>{STATUS_TEXT[r.status ?? ""] ?? r.status ?? "Unknown"}</span>
                  </td>
                  <td>{when(r.started_at)}</td>
                  <td>{r.gpu ? (r.accelerator ?? "GPU") : "CPU"}</td>
                  <td className="mono">{r.commit ?? ""}</td>
                  <td className="small">{[...r.datasets, ...r.inputs].filter((x) => !x.endsWith("/parallax-code")).join(", ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export default function DataPage() {
  const state = useAsync(() => api.adminData(), []);
  return (
    <div className="page">
      <PageHeader
        title="Data and jobs"
        sub="The data behind this site, from the recordings on disk to what the store holds, and every Kaggle run with its status. Nothing is changed here."
      />
      <AsyncBlock state={state} empty={null}>
        {(d) => (
          <>
            <section className="panel" aria-labelledby="site-data">
              <h2 className="panel-title" id="site-data">
                This site's data
              </h2>
              <div className="site-admin-facts">
                <div>
                  <h3 className="results-table-title">Recordings</h3>
                  <KeyValue
                    items={[
                      ["Recording files", `${d.recordings.present} of ${d.recordings.files} found on disk`],
                      ["Size on disk", bytes(d.recordings.bytes)],
                      ["Live streams", String(d.recordings.streams)],
                      ["Recording days", d.recordings.days.join(", ")],
                    ]}
                  />
                  {d.recordings.missing?.length ? (
                    <p className="small job-failed">Not found: {d.recordings.missing.join(", ")}</p>
                  ) : d.recordings.present < d.recordings.files ? (
                    <p className="small job-failed">{d.recordings.files - d.recordings.present} recordings are not on this machine.</p>
                  ) : null}
                </div>
                <div>
                  <h3 className="results-table-title">Perception cache</h3>
                  {d.perception_cache ? (
                    <KeyValue
                      items={[
                        ["Found", d.perception_cache.present ? "Yes" : "No, the live pipeline cannot replay this site"],
                        ["Size", bytes(d.perception_cache.bytes)],
                        ["Built", when(d.perception_cache.modified)],
                        ...(d.perception_cache.name ? [["File", d.perception_cache.name] as [string, string]] : []),
                      ]}
                    />
                  ) : (
                    <p className="small">Not used: this site runs its detector and pose model on every frame.</p>
                  )}
                </div>
                <div>
                  <h3 className="results-table-title">Store ({d.store.backend})</h3>
                  <KeyValue
                    items={[
                      ["Tracklets", String(d.store.counts.tracklet ?? 0)],
                      ["Identities", String(d.store.counts.identity ?? 0)],
                      ["Events", String(d.store.counts.event ?? 0)],
                      ["Alerts", String(d.store.counts.alert ?? 0)],
                      ["Cases", String(d.store.counts.case ?? 0)],
                    ]}
                  />
                </div>
              </div>
            </section>
            {d.kaggle_runs.length ? <Runs runs={d.kaggle_runs} /> : <Empty title="No Kaggle run is recorded on this machine.">Runs appear once a scripts/kaggle_* job has been started here.</Empty>}
          </>
        )}
      </AsyncBlock>
    </div>
  );
}
