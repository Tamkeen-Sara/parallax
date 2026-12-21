import { api, type AdminSite, type SiteInfo } from "../../api";
import { Bar } from "../../components/charts";
import { AsyncBlock, Empty, KeyValue, PageHeader } from "../../components/ui";
import { useAsync } from "../../util";

// Admin, sites (/admin/sites): every site this server holds that you administer, with its data
// class, time zone, cameras and recordings, the perception models, the Module 2 calibration that
// is actually loaded and the agent's model. Read only: a site is changed in its site file.
// Recording names are never shown, so a campus site lists only counts.

const MANAGES = (s: SiteInfo) => s.roles.includes("site_admin") || s.roles.includes("admin");

/** A date on the site's own clock, since every site keeps its own time zone. */
function siteDay(ts: number | null, tz: string): string {
  if (ts === null) return "";
  return new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: tz }).format(new Date(ts * 1000));
}

function span(first: number | null, last: number | null, tz: string): string {
  const a = siteDay(first, tz);
  const b = siteDay(last, tz);
  return a === b ? a : `${a} to ${b}`;
}

function calibrationText(c: AdminSite["calibration"]): string {
  if (!c.source) return "Not loaded yet: Module 2 records its calibration when the live pipeline starts.";
  const from = c.source === "site" ? "this site's own calibration" : c.source === "bundle" ? "the appearance bundle's calibration" : c.source;
  return `Uses ${from}.`;
}

function SitePanel({ info }: { info: SiteInfo }) {
  const state = useAsync(() => api.adminSite(info.site_id), [info.site_id]);
  return (
    <section className="panel site-admin" aria-labelledby={`site-${info.site_id}`}>
      <div className="panel-title-row">
        <h2 className="panel-title mono" id={`site-${info.site_id}`}>
          {info.site_id}
        </h2>
        <span className={`chip-plain site-class site-class-${info.data_class}`}>{info.data_class === "public" ? "Public data" : "Campus data"}</span>
        {info.home ? <span className="muted small">Holds the accounts</span> : null}
      </div>
      <AsyncBlock state={state} empty={null}>
        {(s) => (
          <>
            <p className="small">
              {s.records_only
                ? "Records only: this site has no footage, so it serves its stored records and never starts a live pipeline."
                : `${s.cameras.length} cameras with ${s.cameras.reduce((n, c) => n + c.recordings, 0)} recordings. Times are shown on the site's clock, ${s.timezone}.`}
              {s.data_class === "campus" ? " Campus data stays on the lab network; recording names are not shown." : ""}
            </p>
            {!s.records_only ? (
              <div className="admin-stats">
                <div className="admin-stat">
                  <span className="admin-stat-value num">{s.cameras.length}</span>
                  <span className="admin-stat-label">Cameras</span>
                </div>
                <div className="admin-stat">
                  <span className="admin-stat-value num">{s.cameras.reduce((n, c) => n + c.recordings, 0)}</span>
                  <span className="admin-stat-label">Recordings</span>
                </div>
                <div className={`admin-stat${s.perception.cache ? " tone-ok" : ""}`}>
                  <span className="admin-stat-value num">{s.perception.cache ? "Yes" : "No"}</span>
                  <span className="admin-stat-label">Perception cache used</span>
                </div>
              </div>
            ) : null}
            <div className="table-wrap">
              <table className="table">
                <caption className="visually-hidden">Cameras of {s.site}</caption>
                <thead>
                  <tr>
                    <th>Camera</th>
                    <th>Name</th>
                    <th>Location</th>
                    <th>Source</th>
                    <th className="num">Recordings</th>
                    <th>Recorded</th>
                  </tr>
                </thead>
                <tbody>
                  {(() => {
                    const maxRecordings = Math.max(1, ...s.cameras.map((c) => c.recordings));
                    return s.cameras.map((c) => (
                      <tr key={c.camera_id}>
                        <td className="mono">{c.camera_id}</td>
                        <td>{c.name}</td>
                        <td>{c.location}</td>
                        <td>{c.source}</td>
                        <td className="num">
                          <Bar value={c.recordings} max={maxRecordings} label={`${c.recordings} recordings`} /> {c.recordings}
                        </td>
                        <td>{span(c.first, c.last, s.timezone)}</td>
                      </tr>
                    ));
                  })()}
                </tbody>
              </table>
            </div>
            <div className="site-admin-facts">
              <div>
                <h3 className="results-table-title">Perception</h3>
                <KeyValue
                  items={[
                    ["Detector", s.perception.detector],
                    ["Pose", s.perception.pose],
                    ["Frames sampled", `${s.perception.sample_fps} a second`],
                    ["Perception cache", s.perception.cache ? "Used: detections were computed once and are replayed" : "Not used"],
                  ]}
                />
              </div>
              <div>
                <h3 className="results-table-title">Module 2 calibration</h3>
                <p className="small">{calibrationText(s.calibration)}</p>
                <KeyValue
                  items={[
                    ...Object.entries(s.calibration.values).map(([k, v]): [string, string] => [k, String(v)]),
                    ["Appearance model", s.calibration.embedder ?? ""],
                    ["Gait model", s.calibration.gait ?? ""],
                  ]}
                />
              </div>
              <div>
                <h3 className="results-table-title">Agent</h3>
                <KeyValue
                  items={[
                    ["Provider", s.agent.provider],
                    ["Model", s.agent.model ?? ""],
                    ["Fallback", s.agent.fallback ?? "none"],
                  ]}
                />
              </div>
            </div>
          </>
        )}
      </AsyncBlock>
    </section>
  );
}

export default function SitesPage() {
  const state = useAsync(() => api.sites(), []);
  return (
    <div className="page">
      <PageHeader
        title="Sites"
        sub="The sites this server holds that you administer: their data class, cameras and recordings, the models they run and the calibration in use. A site is changed in its site file, not here."
      />
      <AsyncBlock
        state={state}
        isEmpty={(d) => d.filter(MANAGES).length === 0}
        empty={<Empty title="You administer no site on this server.">A site appears here once an administrator makes you its site administrator.</Empty>}
      >
        {(d) => (
          <>
            {d.filter(MANAGES).map((s) => (
              <SitePanel key={s.site_id} info={s} />
            ))}
          </>
        )}
      </AsyncBlock>
    </div>
  );
}
