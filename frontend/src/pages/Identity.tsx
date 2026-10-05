import { useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type Tracklet } from "../api";
import { useSite } from "../cameras";
import { AsyncBlock, ClipButton, ClipPlayer, Empty, GidChip, IdVerdictDot, Lightbox, PageHeader, Thumb } from "../components/ui";
import { dayKey, fmtDateTime, fmtDay, fmtDuration, fmtPct, fmtShortTime, fmtTime, humanize, useAsync } from "../util";
import { dayCount, outfitCount } from "./People";

export default function IdentityPage() {
  const { gid = "" } = useParams();
  const state = useAsync(() => api.identity(gid), [gid]);
  const { cameraName } = useSite();

  return (
    <div className="page">
      <PageHeader title="Identity" sub={<Link to="/people">All people</Link>} />
      <AsyncBlock state={state} empty={<Empty title={`No identity named ${gid} was found.`} />} isEmpty={(d) => !d || !d.identity}>
        {(d) => {
          const traj = [...(d.trajectory ?? [])].sort((a, b) => a.start_ts - b.start_ts);
          const id = d.identity;
          const outfits = outfitCount(id.outfits);
          const totalTime = traj.reduce((s, t) => s + Math.max(0, t.end_ts - t.start_ts), 0);
          return (
            <>
              <section className="identity-head">
                <Thumb refId={id.thumb_ref ?? traj[0]?.thumb_ref} alt={`Crop of ${id.global_id}`} className="thumb-hero" />
                <div className="identity-main">
                  <div className="identity-title">
                    <GidChip gid={id.global_id} verdict={id.provisional ? "unknown" : "known"} tentative={id.provisional} link={false} />
                    {id.provisional ? <span className="badge provisional">Provisional, not yet confirmed by a second sighting</span> : null}
                  </div>
                  <dl className="identity-stats">
                    <div>
                      <dt>Sightings</dt>
                      <dd className="num">{id.sightings}</dd>
                    </div>
                    <div>
                      <dt>Cameras</dt>
                      <dd className="num">{id.cameras.length}</dd>
                    </div>
                    <div>
                      <dt>Days</dt>
                      <dd className="num">{dayCount(id.days)}</dd>
                    </div>
                    {outfits !== null ? (
                      <div>
                        <dt>Outfits</dt>
                        <dd className="num">{outfits}</dd>
                      </div>
                    ) : null}
                    <div>
                      <dt>Time in view</dt>
                      <dd className="num">{fmtDuration(totalTime) || "0 s"}</dd>
                    </div>
                  </dl>
                  <p className="muted small">
                    First seen {fmtDateTime(id.first_seen)} on {traj[0] ? cameraName(traj[0].camera_id) : "an unknown camera"}. Last seen {fmtDateTime(id.last_seen)}
                    {traj.length ? ` on ${cameraName(traj[traj.length - 1].camera_id)}` : ""}.
                  </p>
                </div>
              </section>
              {traj.length === 0 ? (
                <Empty title="No tracklets are linked to this identity yet." />
              ) : (
                <TrajectoryView traj={traj} cameraOrder={id.cameras} />
              )}
            </>
          );
        }}
      </AsyncBlock>
    </div>
  );
}

interface DayBand {
  key: string;
  label: string;
  start: number;
  end: number;
  x0: number;
  x1: number;
}

const ROW_H = 44;
const MIN_BLOCK_PCT = 0.9;

// Days are laid side by side, each covering only its active span, so overnight gaps do not
// squeeze every sighting into a sliver. Width is proportional to the square root of the span.
function buildDays(traj: Tracklet[]): DayBand[] {
  const groups = new Map<string, { start: number; end: number }>();
  for (const t of traj) {
    const k = dayKey(t.start_ts);
    const g = groups.get(k);
    if (g) {
      g.start = Math.min(g.start, t.start_ts);
      g.end = Math.max(g.end, t.end_ts);
    } else groups.set(k, { start: t.start_ts, end: t.end_ts });
  }
  const list = [...groups.entries()].map(([key, g]) => {
    const span = Math.max(g.end - g.start, 60);
    const pad = Math.max(span * 0.06, 20);
    return { key, start: g.start - pad, end: g.end + pad };
  });
  list.sort((a, b) => a.start - b.start);
  const raw = list.map((d) => Math.sqrt(d.end - d.start));
  const rawTotal = raw.reduce((a, b) => a + b, 0) || 1;
  // No day gets less than an even share's 60 percent, so a short morning stays readable.
  const floor = list.length > 1 ? 0.6 / list.length : 0;
  const weights = raw.map((w) => Math.max(w / rawTotal, floor));
  const total = weights.reduce((a, b) => a + b, 0) || 1;
  const gap = list.length > 1 ? 1.6 : 0;
  const usable = 100 - gap * (list.length - 1);
  let x = 0;
  return list.map((d, i) => {
    const w = (weights[i] / total) * usable;
    const band = { ...d, label: fmtDay(d.start + (d.end - d.start) / 2), x0: x, x1: x + w };
    x += w + gap;
    return band;
  });
}

function xOf(ts: number, days: DayBand[]): number {
  const d = days.find((b) => ts >= b.start && ts <= b.end) ?? days.find((b) => dayKey(ts) === b.key) ?? days[days.length - 1];
  const f = (ts - d.start) / (d.end - d.start || 1);
  return d.x0 + Math.max(0, Math.min(1, f)) * (d.x1 - d.x0);
}

function ticks(d: DayBand): number[] {
  const span = d.end - d.start;
  const steps = [60, 300, 600, 900, 1800, 3600, 7200, 10800];
  const step = steps.find((s) => span / s <= 4) ?? 21600;
  const out: number[] = [];
  for (let t = Math.ceil(d.start / step) * step; t <= d.end; t += step) out.push(t);
  return out;
}

function TrajectoryView({ traj, cameraOrder }: { traj: Tracklet[]; cameraOrder: string[] }) {
  const { cameraName, cameraLocation, cameras } = useSite();
  const [hover, setHover] = useState<string | null>(null);
  const [box, setBox] = useState<Tracklet | null>(null);
  const [clip, setClip] = useState<Tracklet | null>(null);
  const rowRefs = useRef(new Map<string, HTMLTableRowElement>());

  const days = useMemo(() => buildDays(traj), [traj]);
  const rows = useMemo(() => {
    const seen = new Set(traj.map((t) => t.camera_id));
    const order = [...(cameras.data ?? []).map((c) => c.camera_id), ...cameraOrder, ...traj.map((t) => t.camera_id)];
    return [...new Set(order)].filter((c) => seen.has(c));
  }, [traj, cameraOrder, cameras.data]);
  const rowIndex = (cam: string) => rows.indexOf(cam);
  const height = rows.length * ROW_H;

  const blocks = traj.map((t, i) => {
    const x0 = xOf(t.start_ts, days);
    const x1 = Math.max(xOf(t.end_ts, days), x0 + MIN_BLOCK_PCT);
    return { t, i, x0, x1, y: rowIndex(t.camera_id) * ROW_H + ROW_H / 2 };
  });

  const handoffs = blocks.slice(1).map((b, k) => {
    const a = blocks[k];
    return { a, b, gap: b.t.start_ts - a.t.end_ts, sameDay: dayKey(a.t.end_ts) === dayKey(b.t.start_ts) };
  });

  const counts = { known: 0, unknown: 0, ambiguous: 0 } as Record<string, number>;
  traj.forEach((t) => (counts[t.verdict ?? "unknown"] = (counts[t.verdict ?? "unknown"] ?? 0) + 1));

  const focus = (id: string) => {
    setHover(id);
    rowRefs.current.get(id)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  return (
    <>
      <section className="panel trajectory">
        <div className="panel-title-row">
          <h2 className="panel-title">Trajectory</h2>
          <div className="legend" aria-label="Legend">
            <span>
              <i className="sw idv-known" /> Known match {counts.known ? <span className="num muted">{counts.known}</span> : null}
            </span>
            <span>
              <i className="sw idv-unknown" /> New or unknown {counts.unknown ? <span className="num muted">{counts.unknown}</span> : null}
            </span>
            <span>
              <i className="sw idv-ambiguous" /> Ambiguous {counts.ambiguous ? <span className="num muted">{counts.ambiguous}</span> : null}
            </span>
          </div>
        </div>
        <div className="traj">
          <div className="traj-labels" style={{ paddingTop: 34 }}>
            {rows.map((c) => (
              <div key={c} className="traj-cam" style={{ height: ROW_H }}>
                <span className="traj-cam-name">{cameraName(c)}</span>
                <span className="traj-cam-loc">{cameraLocation(c)}</span>
              </div>
            ))}
          </div>
          <div className="traj-plot">
            <div className="traj-days">
              {days.map((d) => (
                <div key={d.key} className="traj-day" style={{ left: `${d.x0}%`, width: `${d.x1 - d.x0}%` }}>
                  <span className="traj-day-label">{d.label}</span>
                  {ticks(d).map((t) => (
                    <span key={t} className="traj-tick" style={{ left: `${((t - d.start) / (d.end - d.start)) * 100}%` }}>
                      {fmtShortTime(t)}
                    </span>
                  ))}
                </div>
              ))}
            </div>
            <div className="traj-body" style={{ height }}>
              {rows.map((c, i) => (
                <div key={c} className="traj-lane" style={{ top: i * ROW_H, height: ROW_H }} />
              ))}
              {days.map((d) => (
                <div key={d.key} className="traj-dayband" style={{ left: `${d.x0}%`, width: `${d.x1 - d.x0}%` }} />
              ))}
              <svg className="traj-links" viewBox={`0 0 100 ${height}`} preserveAspectRatio="none" aria-hidden="true">
                {handoffs.map(({ a, b, sameDay }) => {
                  const xa = a.x1;
                  const xb = b.x0;
                  const mid = (xa + xb) / 2;
                  const lit = hover === a.t.tracklet_id || hover === b.t.tracklet_id;
                  return (
                    <path
                      key={`${a.t.tracklet_id}-${b.t.tracklet_id}`}
                      d={`M ${xa} ${a.y} C ${mid} ${a.y}, ${mid} ${b.y}, ${xb} ${b.y}`}
                      className={`traj-link${sameDay ? "" : " overnight"}${lit ? " lit" : ""}`}
                      vectorEffect="non-scaling-stroke"
                    />
                  );
                })}
              </svg>
              {blocks.map(({ t, i, x0, x1, y }) => (
                <button
                  key={t.tracklet_id}
                  type="button"
                  className={`traj-block idv-${t.verdict ?? "unknown"}${hover === t.tracklet_id ? " lit" : ""}`}
                  style={{ left: `${x0}%`, width: `${x1 - x0}%`, top: y - 9 }}
                  onMouseEnter={() => setHover(t.tracklet_id)}
                  onMouseLeave={() => setHover(null)}
                  onFocus={() => setHover(t.tracklet_id)}
                  onBlur={() => setHover(null)}
                  onClick={() => focus(t.tracklet_id)}
                  aria-label={`Sighting ${i + 1} on ${cameraName(t.camera_id)} at ${fmtDateTime(t.start_ts)}, ${t.verdict ?? "unknown"}`}
                  title={`${i + 1}. ${cameraName(t.camera_id)}, ${fmtDateTime(t.start_ts)} for ${fmtDuration(t.end_ts - t.start_ts)}`}
                >
                  <span className="traj-seq">{i + 1}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
        {handoffs.length > 0 ? (
          <ol className="handoffs" aria-label="Camera handoffs">
            {handoffs.map(({ a, b, gap, sameDay }, k) => (
              <li key={k} className={hover === a.t.tracklet_id || hover === b.t.tracklet_id ? "lit" : undefined}>
                <span className="num">{k + 1}</span>
                <span>{cameraName(a.t.camera_id)}</span>
                <span className="handoff-arrow" aria-hidden="true" />
                <span>{cameraName(b.t.camera_id)}</span>
                <span className="muted">{sameDay ? `after ${fmtDuration(Math.max(0, gap))}` : `next day, ${fmtDay(b.t.start_ts)}`}</span>
              </li>
            ))}
          </ol>
        ) : null}
      </section>

      <section className="panel">
        <h2 className="panel-title">Sightings</h2>
        <div className="table-wrap">
          <table className="table tracklets">
            <thead>
              <tr>
                <th className="col-num">#</th>
                <th className="col-thumb">Crop</th>
                <th>Camera</th>
                <th>Seen</th>
                <th>Duration</th>
                <th>Match</th>
                <th className="col-num">Detection</th>
                <th className="col-num">Visibility</th>
                <th>Attributes</th>
                <th>Footage</th>
              </tr>
            </thead>
            <tbody>
              {traj.map((t, i) => (
                <tr
                  key={t.tracklet_id}
                  ref={(el) => {
                    if (el) rowRefs.current.set(t.tracklet_id, el);
                    else rowRefs.current.delete(t.tracklet_id);
                  }}
                  className={hover === t.tracklet_id ? "lit" : undefined}
                  onMouseEnter={() => setHover(t.tracklet_id)}
                  onMouseLeave={() => setHover(null)}
                >
                  <td className="col-num num">{i + 1}</td>
                  <td className="col-thumb">
                    <Thumb refId={t.thumb_ref} alt={`Crop from sighting ${i + 1}`} className="thumb-person" onClick={t.thumb_ref ? () => setBox(t) : undefined} />
                  </td>
                  <td>
                    {cameraName(t.camera_id)}
                    <span className="row-sub mono">{t.tracklet_id}</span>
                  </td>
                  <td className="num">
                    {fmtDay(t.start_ts)}
                    <span className="row-sub">
                      {fmtTime(t.start_ts)} to {fmtTime(t.end_ts)}
                    </span>
                  </td>
                  <td className="num">{fmtDuration(t.end_ts - t.start_ts)}</td>
                  <td>
                    <span className="verdict-cell">
                      <IdVerdictDot verdict={t.verdict} />
                      {humanize(t.verdict ?? "unknown")}
                    </span>
                  </td>
                  <td className="col-num num">{fmtPct(t.mean_score)}</td>
                  <td className="col-num num">{fmtPct(t.visibility)}</td>
                  <td>
                    <div className="terms">
                      {Object.entries(t.attributes ?? {})
                        .slice(0, 5)
                        .map(([k, v]) => (
                          <span key={k} className="term">
                            {typeof v === "string" || typeof v === "number" ? `${k.replace(/_/g, " ")}: ${v}` : k.replace(/_/g, " ")}
                          </span>
                        ))}
                    </div>
                  </td>
                  <td>
                    <ClipButton label="Watch" onClick={() => setClip(t)} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      {box?.thumb_ref ? (
        <Lightbox refId={box.thumb_ref} caption={`${cameraName(box.camera_id)}, ${fmtDateTime(box.start_ts)}`} onClose={() => setBox(null)} />
      ) : null}
      {clip ? (
        <ClipPlayer subject={{ tracklet_id: clip.tracklet_id }} caption={`${cameraName(clip.camera_id)}, ${fmtDateTime(clip.start_ts)} for ${fmtDuration(clip.end_ts - clip.start_ts)}`} onClose={() => setClip(null)} />
      ) : null}
    </>
  );
}
