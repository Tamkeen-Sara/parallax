import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { niceTop, seriesPerCamera, siteDays, type CameraSeries } from "../analytics";
import { api, type ActivityCounts, type AnalyticsQuery, type CameraHealth, type Dwell, type Flows, type Occupancy, type UnknownRate } from "../api";
import { useSite } from "../cameras";
import { Empty, ErrorNote, Loading, PageHeader } from "../components/ui";
import { fmtDateTime, fmtDay, fmtDuration, fmtPct, fmtShortTime, humanize, useAsync } from "../util";

// Insights, analytics (/insights/analytics): the public analytics of a site (Phase A P2) over one
// footage day or everything stored, for every camera or one. Each block names the stored records
// that produced its numbers and the ground truth it is checked against, as the server reports
// them, so no number appears without its producer. Times are footage times on the site's clock.
// The charts use one hue: every mark is a count or a share of one thing, so colour never has to
// tell series apart, and each chart has the table beside it or under it.

const BINS = [
  { s: 300, label: "5 minutes" },
  { s: 900, label: "15 minutes" },
  { s: 3600, label: "1 hour" },
];
const SHOWN_CAMERAS = 12;

interface Bundle {
  occupancy: Occupancy;
  flows: Flows;
  dwell: Dwell;
  activity: ActivityCounts;
  unknown: UnknownRate;
  health: CameraHealth;
}

function Provenance({ source, truth }: { source: string; truth: string }) {
  return (
    <dl className="an-prov small">
      <dt>Source</dt>
      <dd>{source}</dd>
      <dt>Checked against</dt>
      <dd>{truth}</dd>
    </dl>
  );
}

function Bar({ value, max, label }: { value: number; max: number; label: string }) {
  const w = max > 0 ? Math.max(value > 0 ? 2 : 0, (value / max) * 100) : 0;
  return (
    <span className="an-cellbar" aria-label={label}>
      <span className="an-cellbar-fill" style={{ width: `${w}%` }} />
    </span>
  );
}

const CW = 720;
const CH = 44;

function CameraRow({ s, lo, hi, top, name, onHover }: { s: CameraSeries; lo: number; hi: number; top: number; name: string; onHover: (t: string | null) => void }) {
  const span = Math.max(1, hi - lo);
  const x = (t: number) => ((Math.min(Math.max(t, lo), hi) - lo) / span) * CW;
  return (
    <li className="an-row">
      <span className="an-row-name" title={s.camera_id}>
        {name}
      </span>
      <svg viewBox={`0 0 ${CW} ${CH}`} preserveAspectRatio="none" className="an-spark" role="img" aria-label={`${name}: at most ${s.peak} people in one bin`}>
        <line x1={0} x2={CW} y1={CH - 0.5} y2={CH - 0.5} className="an-base" />
        {s.bins.map((b) => {
          const x0 = x(b.bin_start);
          const w = Math.max(1.5, x(b.bin_end) - x0 - 0.5);
          const h = Math.max(1, (b.people / top) * (CH - 4));
          const text = `${name}, ${fmtDateTime(b.bin_start)} to ${fmtShortTime(b.bin_end)}: ${b.people} ${b.people === 1 ? "person" : "people"}`;
          return (
            <rect
              key={b.bin_start}
              x={x0}
              y={CH - h}
              width={w}
              height={h}
              className={b.people === s.peak ? "an-col peak" : "an-col"}
              onMouseEnter={() => onHover(text)}
              onMouseLeave={() => onHover(null)}
            >
              <title>{text}</title>
            </rect>
          );
        })}
      </svg>
      <span className="an-row-peak num small">
        {s.peak} at {s.peakAt === null ? "" : fmtShortTime(s.peakAt)}
      </span>
    </li>
  );
}

function OccupancyBlock({ occ, lo, hi, cameraName }: { occ: Occupancy; lo: number; hi: number; cameraName: (id: string) => string }) {
  const [all, setAll] = useState(false);
  const [hover, setHover] = useState<string | null>(null);
  const series = useMemo(() => seriesPerCamera(occ.rows), [occ.rows]);
  if (series.length === 0) return <Empty title="Nobody was in view in this range">Pick another day or every day with footage.</Empty>;
  const top = niceTop(Math.max(...series.map((s) => s.peak)));
  const shown = all ? series : series.slice(0, SHOWN_CAMERAS);
  const tc = occ.truth_check;
  return (
    <>
      <p className="small muted an-scale">
        Each bar is one {fmtDuration(occ.bin_seconds)} bin; every row shares the scale of 0 to {top} people. Busiest cameras first. {fmtDateTime(lo)} on
        the left, {fmtDateTime(hi)} on the right.
      </p>
      <p className="an-readout small num" aria-live="polite">
        {hover ?? "Point at a bar to read it."}
      </p>
      <ol className="an-rows">
        {shown.map((s) => (
          <CameraRow key={s.camera_id} s={s} lo={lo} hi={hi} top={top} name={cameraName(s.camera_id)} onHover={setHover} />
        ))}
      </ol>
      {series.length > SHOWN_CAMERAS ? (
        <button type="button" className="btn btn-small btn-quiet" onClick={() => setAll(!all)}>
          {all ? `Show the ${SHOWN_CAMERAS} busiest` : `Show all ${series.length} cameras`}
        </button>
      ) : null}
      <h3>Peak hours</h3>
      <HourBars hours={occ.hours} peaks={occ.peak_hours.map((h) => h.hour)} />
      {tc ? (
        <p className="small">
          Checked on {tc.clips_checked} labelled clips: {tc.clips_below_lower_bound} show fewer people than the labels name ({fmtPct(tc.clips_checked ? tc.clips_below_lower_bound / tc.clips_checked : 0)}). {tc.note}.
        </p>
      ) : null}
    </>
  );
}

function HourBars({ hours, peaks }: { hours: { hour: number; people: number }[]; peaks: number[] }) {
  const by = new Map(hours.map((h) => [h.hour, h.people]));
  const top = niceTop(Math.max(1, ...hours.map((h) => h.people)));
  const W = 720;
  const H = 120;
  const B = 18;
  const bw = W / 24;
  return (
    <svg viewBox={`0 0 ${W} ${H + B}`} className="an-hours" role="img" aria-label={`People seen per hour of the day; busiest ${peaks.map((h) => `${h}:00`).join(", ")}`}>
      <line x1={0} x2={W} y1={H + 0.5} y2={H + 0.5} className="an-base" />
      {Array.from({ length: 24 }, (_, h) => {
        const v = by.get(h) ?? 0;
        const bh = v ? Math.max(1, (v / top) * (H - 14)) : 0;
        return (
          <g key={h}>
            <rect x={h * bw + 2} y={H - bh} width={bw - 4} height={bh} rx={2} className={peaks.includes(h) ? "an-col peak" : "an-col"}>
              <title>{`${h}:00 to ${h + 1}:00: ${v} ${v === 1 ? "person" : "people"}`}</title>
            </rect>
            {peaks.includes(h) && v ? (
              <text x={h * bw + bw / 2} y={H - bh - 4} textAnchor="middle" className="an-label">
                {v}
              </text>
            ) : null}
            {h % 3 === 0 ? (
              <text x={h * bw + bw / 2} y={H + 14} textAnchor="middle" className="an-label">
                {h}:00
              </text>
            ) : null}
          </g>
        );
      })}
    </svg>
  );
}

function Tile({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="an-tile">
      <span className="an-tile-label small">{label}</span>
      <span className="an-tile-value num">{value}</span>
      <span className="an-tile-sub small muted">{sub}</span>
    </div>
  );
}

export default function AnalyticsPage() {
  const { cameras, cameraName } = useSite();
  const cat = useAsync(() => api.analyticsCatalogue(), []);
  const [day, setDay] = useState("");
  const [camera, setCamera] = useState("");
  const [bin, setBin] = useState(900);
  const days = useMemo(() => siteDays(cat.data?.data_from, cat.data?.data_to), [cat.data]);
  const chosen = days.find((d) => d.key === day);
  const q: AnalyticsQuery = { ...(chosen ? { ts_from: chosen.start, ts_to: chosen.end } : {}), ...(camera ? { camera_id: camera } : {}) };
  const data = useAsync<Bundle>(
    async () => {
      const [occupancy, flows, dwell, activity, unknown, health] = await Promise.all([
        api.analytic<Occupancy>("occupancy", { ...q, bin_s: bin }),
        api.analytic<Flows>("flows", q),
        api.analytic<Dwell>("dwell", q),
        api.analytic<ActivityCounts>("activity_counts", q),
        api.analytic<UnknownRate>("unknown_rate", q),
        api.analytic<CameraHealth>("camera_health", q),
      ]);
      return { occupancy, flows, dwell, activity, unknown, health };
    },
    [day, camera, bin, cat.data?.data_from],
  );

  const empty = cat.data && cat.data.data_from === null;
  const d = data.data;
  const lo = d?.occupancy.ts_from ?? chosen?.start ?? 0;
  const hi = d?.occupancy.ts_to ?? chosen?.end ?? 0;
  const busiest = d ? [...d.occupancy.peak_per_camera].sort((a, b) => b.people - a.people)[0] : undefined;
  const moves = d ? d.flows.rows.reduce((n, r) => n + r.moves, 0) : 0;
  const troubled = d ? d.health.rows.filter((r) => r.feeds_dropped > 0 || Object.keys(r.health_alerts).length > 0).length : 0;
  const maxFlow = d ? Math.max(0, ...d.flows.rows.map((r) => r.moves)) : 0;
  const maxDwell = d ? Math.max(0, ...d.dwell.rows.map((r) => r.p90_s)) : 0;
  const maxObserved = d ? Math.max(0, ...d.health.rows.map((r) => r.observed_s)) : 0;

  return (
    <div className="page">
      <PageHeader
        title="Analytics"
        sub={
          <>
            How the site was used: who was where and when, how people moved between cameras, what Module 1 raised and how well the cameras ran. Every
            block says which records produced it and what it is checked against. The detailed record behind it is the{" "}
            <Link to="/insights/activity">activity log</Link>.
          </>
        }
      />
      {cat.error ? <ErrorNote message={cat.error} onRetry={cat.reload} /> : null}
      {empty ? (
        <Empty title="This site has stored nothing yet">Analytics appear once the live pipeline or a replay has stored tracklets.</Empty>
      ) : (
        <>
          <form className="panel search-form" onSubmit={(e) => e.preventDefault()} aria-label="Choose the range of the analytics">
            <label className="field">
              <span>Day</span>
              <select value={day} onChange={(e) => setDay(e.target.value)}>
                <option value="">Every day with footage</option>
                {days.map((x) => (
                  <option key={x.key} value={x.key}>
                    {fmtDay(x.start + 12 * 3600)}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Camera</span>
              <select value={camera} onChange={(e) => setCamera(e.target.value)}>
                <option value="">Every camera</option>
                {(cameras.data ?? []).map((c) => (
                  <option key={c.camera_id} value={c.camera_id}>
                    {c.name || c.camera_id}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Occupancy bin</span>
              <select value={bin} onChange={(e) => setBin(Number(e.target.value))}>
                {BINS.map((b) => (
                  <option key={b.s} value={b.s}>
                    {b.label}
                  </option>
                ))}
              </select>
            </label>
          </form>

          {data.error ? (
            <ErrorNote message={data.error} onRetry={data.reload} />
          ) : !d ? (
            <Loading />
          ) : (
            <>
              <div className="an-tiles">
                <Tile
                  label="Busiest moment"
                  value={busiest ? `${busiest.people} people` : "Nobody"}
                  sub={busiest ? `${cameraName(busiest.camera_id)}, ${fmtDateTime(busiest.bin_start)}` : "in this range"}
                />
                <Tile label="Moves between cameras" value={String(moves)} sub={`by ${d.flows.identities} identified people`} />
                <Tile
                  label="Unknown person rate"
                  value={d.unknown.site.unknown_rate === null ? "None decided" : fmtPct(d.unknown.site.unknown_rate, 1)}
                  sub={`${d.unknown.site.unknown} new of ${d.unknown.site.known + d.unknown.site.unknown + d.unknown.site.ambiguous} decided tracklets`}
                />
                <Tile label="Cameras with trouble" value={String(troubled)} sub={`of ${d.health.rows.length}, by dropped feeds or health alerts`} />
              </div>

              <section className="panel an-block" aria-labelledby="an-occ">
                <h2 id="an-occ">{d.occupancy.title}</h2>
                <OccupancyBlock occ={d.occupancy} lo={lo} hi={hi} cameraName={cameraName} />
                <Provenance source={d.occupancy.source} truth={d.occupancy.ground_truth} />
              </section>

              <section className="panel an-block" aria-labelledby="an-flows">
                <h2 id="an-flows">{d.flows.title}</h2>
                {d.flows.rows.length === 0 ? (
                  <p className="muted">No identified person was seen on two cameras in this range.</p>
                ) : (
                  <div className="table-wrap">
                    <table className="table">
                      <thead>
                        <tr>
                          <th scope="col">From</th>
                          <th scope="col">To</th>
                          <th scope="col">Moves</th>
                          <th scope="col">People</th>
                          <th scope="col">Median transit</th>
                          <th scope="col">Shortest</th>
                        </tr>
                      </thead>
                      <tbody>
                        {d.flows.rows.slice(0, 20).map((r) => (
                          <tr key={`${r.from_camera}>${r.to_camera}`}>
                            <td>{cameraName(r.from_camera)}</td>
                            <td>{cameraName(r.to_camera)}</td>
                            <td className="num">
                              <Bar value={r.moves} max={maxFlow} label={`${r.moves} moves`} /> {r.moves}
                            </td>
                            <td className="num">{r.people}</td>
                            <td className="num">{fmtDuration(r.median_transit_s)}</td>
                            <td className="num">{fmtDuration(r.min_transit_s)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {d.flows.rows.length > 20 ? <p className="small muted">The 20 busiest of {d.flows.rows.length} pairs of cameras.</p> : null}
                <Provenance source={d.flows.source} truth={d.flows.ground_truth} />
              </section>

              <section className="panel an-block" aria-labelledby="an-dwell">
                <h2 id="an-dwell">{d.dwell.title}</h2>
                <p className="small muted">
                  Zones: {d.dwell.zones_from}. Sightings of one person less than {fmtDuration(d.dwell.visit_gap_seconds)} apart count as one visit. The bar
                  is the 90th percentile.
                </p>
                {d.dwell.rows.length === 0 ? (
                  <p className="muted">No visits in this range.</p>
                ) : (
                  <div className="table-wrap">
                    <table className="table">
                      <thead>
                        <tr>
                          <th scope="col">Zone</th>
                          <th scope="col">Visits</th>
                          <th scope="col">Median</th>
                          <th scope="col">90th percentile</th>
                          <th scope="col">Longest</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[...d.dwell.rows]
                          .sort((a, b) => b.visits - a.visits)
                          .map((r) => (
                            <tr key={r.zone}>
                              <td>{r.cameras.length === 1 && r.cameras[0] === r.zone ? cameraName(r.zone) : humanize(r.zone)}</td>
                              <td className="num">{r.visits}</td>
                              <td className="num">{fmtDuration(r.median_s)}</td>
                              <td className="num">
                                <Bar value={r.p90_s} max={maxDwell} label={`90th percentile ${fmtDuration(r.p90_s)}`} /> {fmtDuration(r.p90_s)}
                              </td>
                              <td className="num">{fmtDuration(r.max_s)}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                )}
                <Provenance source={d.dwell.source} truth={d.dwell.ground_truth} />
              </section>

              <section className="panel an-block" aria-labelledby="an-act">
                <h2 id="an-act">{d.activity.title}</h2>
                <div className="an-pair">
                  <div>
                    <h3>Raised by Module 1</h3>
                    <CountTable rows={d.activity.rows.map((r) => ({ camera: cameraName(r.camera_id), what: humanize(r.kind), count: r.count }))} none="No events in this range." />
                  </div>
                  {d.activity.labelled ? (
                    <div>
                      <h3>Labelled in MEVA</h3>
                      <CountTable rows={d.activity.labelled.map((r) => ({ camera: cameraName(r.camera_id), what: humanize(r.activity), count: r.count }))} none="No labelled activities in this range." />
                    </div>
                  ) : null}
                </div>
                {d.activity.matched_note ? <p className="small muted">{d.activity.matched_note}</p> : null}
                <Provenance source={d.activity.source} truth={d.activity.ground_truth} />
              </section>

              <section className="panel an-block" aria-labelledby="an-unknown">
                <h2 id="an-unknown">{d.unknown.title}</h2>
                <p className="small muted">The share of decided tracklets that Module 2 could not match to anyone known, so it enrolled a new provisional id.</p>
                <div className="table-wrap">
                  <table className="table">
                    <thead>
                      <tr>
                        <th scope="col">Camera</th>
                        <th scope="col">Unknown rate</th>
                        <th scope="col">Known</th>
                        <th scope="col">Unknown</th>
                        <th scope="col">Ambiguous</th>
                        <th scope="col">Not decided</th>
                      </tr>
                    </thead>
                    <tbody>
                      {d.unknown.rows.map((r) => (
                        <tr key={r.camera_id}>
                          <td>{cameraName(r.camera_id ?? "")}</td>
                          <td className="num">
                            {r.unknown_rate === null ? (
                              <span className="muted">none decided</span>
                            ) : (
                              <>
                                <Bar value={r.unknown_rate} max={1} label={`${fmtPct(r.unknown_rate, 1)} unknown`} /> {fmtPct(r.unknown_rate, 1)}
                              </>
                            )}
                          </td>
                          <td className="num">{r.known}</td>
                          <td className="num">{r.unknown}</td>
                          <td className="num">{r.ambiguous}</td>
                          <td className="num">{r.undecided}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <Provenance source={d.unknown.source} truth={d.unknown.ground_truth} />
              </section>

              <section className="panel an-block" aria-labelledby="an-health">
                <h2 id="an-health">{d.health.title}</h2>
                <div className="table-wrap">
                  <table className="table">
                    <thead>
                      <tr>
                        <th scope="col">Camera</th>
                        <th scope="col">Recordings</th>
                        <th scope="col">Footage observed</th>
                        <th scope="col">Feeds dropped</th>
                        <th scope="col">Health alerts</th>
                      </tr>
                    </thead>
                    <tbody>
                      {d.health.rows.map((r) => {
                        const alerts = Object.entries(r.health_alerts);
                        return (
                          <tr key={r.camera_id}>
                            <td>
                              <Link to={`/monitor/cameras/${encodeURIComponent(r.camera_id)}`}>{cameraName(r.camera_id)}</Link>
                            </td>
                            <td className="num">{r.recordings}</td>
                            <td className="num">
                              <Bar value={r.observed_s} max={maxObserved} label={`${fmtDuration(r.observed_s)} observed`} /> {fmtDuration(r.observed_s)}
                            </td>
                            <td className={r.feeds_dropped ? "num an-trouble" : "num"}>{r.feeds_dropped}</td>
                            <td className={alerts.length ? "an-trouble" : "muted"}>{alerts.length ? alerts.map(([k, n]) => `${humanize(k)} ${n}`).join(", ") : "none"}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <Provenance source={d.health.source} truth={d.health.ground_truth} />
              </section>
            </>
          )}
        </>
      )}
    </div>
  );
}

function CountTable({ rows, none }: { rows: { camera: string; what: string; count: number }[]; none: string }) {
  if (rows.length === 0) return <p className="muted">{none}</p>;
  const max = Math.max(...rows.map((r) => r.count));
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th scope="col">Camera</th>
            <th scope="col">Kind</th>
            <th scope="col">Count</th>
          </tr>
        </thead>
        <tbody>
          {[...rows]
            .sort((a, b) => b.count - a.count)
            .slice(0, 25)
            .map((r) => (
              <tr key={`${r.camera}|${r.what}`}>
                <td>{r.camera}</td>
                <td>{r.what}</td>
                <td className="num">
                  <Bar value={r.count} max={max} label={`${r.count}`} /> {r.count}
                </td>
              </tr>
            ))}
        </tbody>
      </table>
    </div>
  );
}
