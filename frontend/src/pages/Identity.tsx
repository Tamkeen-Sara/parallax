import { useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type Tracklet } from "../api";
import { useSite } from "../cameras";
import { useSession } from "../session";
import { AsyncBlock, ClipButton, ClipPlayer, Empty, GidChip, IdVerdictDot, Lightbox, PageHeader, Thumb } from "../components/ui";
import { dayKey, fmtDateTime, fmtDay, fmtDuration, fmtPct, fmtShortTime, fmtTime, humanize, useAsync } from "../util";
import { dayCount, outfitCount } from "./People";

export default function IdentityPage() {
  const { gid = "" } = useParams();
  const state = useAsync(() => api.identity(gid), [gid]);
  const { cameraName } = useSite();
  const { canAct } = useSession();

  return (
    <div className="page">
      <PageHeader
        title="Identity"
        sub={
          <>
            <Link to="/investigate/people">All people</Link>{" "}
            <span aria-hidden="true">|</span>{" "}
            <Link to={`/investigate/people/${encodeURIComponent(state.data?.identity.global_id ?? gid)}/replay`}>Replay this path on the site</Link>
            {canAct ? (
              <>
                {" "}
                <span aria-hidden="true">|</span>{" "}
                <Link to={`/investigate/watchlist?add=${encodeURIComponent(state.data?.identity.global_id ?? gid)}`}>Add to the watchlist</Link>
              </>
            ) : null}
          </>
        }
      />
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
                  {(d.name_links ?? []).map((l) => (
                    <p key={l.id} className="small" role="status">
                      <strong>{l.name}</strong>, {l.status === "confirmed" ? "confirmed by an operator" : l.status === "rejected" ? "rejected by an operator" : "inferred"}:
                      labelled teacher {l.teacher_labels} times in {l.classes.length} of this teacher's classes ({l.classes.map((c) => c.room).filter((r, k, a) => a.indexOf(r) === k).join(", ")}).{" "}
                      {l.status !== "confirmed" ? (
                        <button type="button" className="linklike" onClick={() => api.reviewTeacherLink(l.global_id, l.name, "confirmed").then(state.reload)}>
                          Confirm
                        </button>
                      ) : null}{" "}
                      {l.status !== "rejected" ? (
                        <button type="button" className="linklike" onClick={() => api.reviewTeacherLink(l.global_id, l.name, "rejected").then(state.reload)}>
                          Not this person
                        </button>
                      ) : null}
                    </p>
                  ))}
                  {id.merged_from ? (
                    <p className="small muted" role="status">
                      {id.merged_from} was merged into {id.global_id} as the same person; showing {id.global_id}.
                    </p>
                  ) : null}
                  <dl className="identity-stats">
                    <div>
                      <dt title="Separate visits, not raw tracklets: a long stay cut into several tracklets counts once.">Sightings</dt>
                      <dd className="num">{id.visits}</dd>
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

// A stay is a run of consecutive tracklets on one camera with almost no gap between them. The tracker
// cuts a long stay into chunks (so a person who sits in view still gets an id), so several chunks in a
// row mean "still there", not "moved". Only a change of camera, or a long gap, starts a new step.
const STAY_GAP_S = 10;
const COL = 96;
const LANE_H = 56;
const PAD_X = 28;

interface Stay {
  key: string;
  camera: string;
  items: { t: Tracklet; seq: number }[];
  start: number;
  end: number;
}

function buildStays(traj: Tracklet[]): Stay[] {
  const out: Stay[] = [];
  traj.forEach((t, i) => {
    const last = out[out.length - 1];
    if (last && last.camera === t.camera_id && t.start_ts - last.end <= STAY_GAP_S) {
      last.items.push({ t, seq: i + 1 });
      last.end = Math.max(last.end, t.end_ts);
    } else out.push({ key: t.tracklet_id, camera: t.camera_id, items: [{ t, seq: i + 1 }], start: t.start_ts, end: t.end_ts });
  });
  return out;
}

function TrajectoryView({ traj, cameraOrder }: { traj: Tracklet[]; cameraOrder: string[] }) {
  const { cameraName, cameraLocation, cameras } = useSite();
  const [hover, setHover] = useState<string | null>(null);
  const [box, setBox] = useState<Tracklet | null>(null);
  const [clip, setClip] = useState<Tracklet | null>(null);
  const rowRefs = useRef(new Map<string, HTMLTableRowElement>());

  const rows = useMemo(() => {
    const seen = new Set(traj.map((t) => t.camera_id));
    const order = [...(cameras.data ?? []).map((c) => c.camera_id), ...cameraOrder, ...traj.map((t) => t.camera_id)];
    return [...new Set(order)].filter((c) => seen.has(c));
  }, [traj, cameraOrder, cameras.data]);
  const rowIndex = (cam: string) => rows.indexOf(cam);
  const stays = useMemo(() => buildStays(traj), [traj]);
  const height = rows.length * LANE_H;
  const width = stays.length * COL + PAD_X * 2;
  const cx = (i: number) => PAD_X + i * COL + COL / 2;
  const cy = (cam: string) => rowIndex(cam) * LANE_H + LANE_H / 2;
  const steps = stays.slice(1).map((b, k) => {
    const a = stays[k];
    const gap = b.start - a.end;
    return { a, b, k, gap, move: a.camera !== b.camera, newDay: dayKey(a.end) !== dayKey(b.start) };
  });
  const hoverStay = (s: Stay) => s.items.some((x) => x.t.tracklet_id === hover);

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
        <p className="muted small traj-note">
          Each pill is one stay on a camera. Several tracklets in a row on the same camera are one stay that the tracker cut into pieces, so they do not mean the person moved. A line between two pills means they were seen next, and the time under a pill is when the stay began.
        </p>
        <div className="traj2">
          <div className="traj-labels" style={{ paddingTop: 30 }}>
            {rows.map((c) => (
              <div key={c} className="traj-cam" style={{ height: LANE_H }}>
                <span className="traj-cam-name">{cameraName(c)}</span>
                <span className="traj-cam-loc">{cameraLocation(c)}</span>
              </div>
            ))}
          </div>
          <div className="traj2-scroll">
            <div className="traj2-canvas" style={{ width }}>
              {stays.map((s, i) =>
                i === 0 || dayKey(stays[i - 1].end) !== dayKey(s.start) ? (
                  <span key={`d${s.key}`} className="traj2-day" style={{ left: PAD_X + i * COL }}>
                    {fmtDay(s.start)}
                  </span>
                ) : null,
              )}
              <div className="traj-body" style={{ height, marginTop: 30 }}>
                {rows.map((c, i) => (
                  <div key={c} className="traj-lane" style={{ top: i * LANE_H, height: LANE_H }} />
                ))}
                <svg className="traj2-links" width={width} height={height} aria-hidden="true">
                  {steps.map(({ a, b, k, newDay }) => {
                    const x1 = cx(k) + 31;
                    const x2 = cx(k + 1) - 31;
                    const y1 = cy(a.camera);
                    const y2 = cy(b.camera);
                    const mid = (x1 + x2) / 2;
                    const lit = hoverStay(a) || hoverStay(b);
                    return <path key={k} d={`M ${x1} ${y1} C ${mid} ${y1}, ${mid} ${y2}, ${x2} ${y2}`} className={`traj-link${newDay ? " overnight" : ""}${lit ? " lit" : ""}`} />;
                  })}
                </svg>
                {stays.map((s, i) => {
                  const first = s.items[0];
                  const verdict = s.items.some((x) => x.t.verdict === "ambiguous") ? "ambiguous" : s.items.every((x) => x.t.verdict === "known") ? "known" : s.items[0].t.verdict ?? "unknown";
                  const label = s.items.length > 1 ? `${first.seq} to ${s.items[s.items.length - 1].seq}` : `${first.seq}`;
                  return (
                    <button
                      key={s.key}
                      type="button"
                      className={`traj-block traj2-pill idv-${verdict}${hoverStay(s) ? " lit" : ""}`}
                      style={{ left: cx(i) - 31, width: 62, top: cy(s.camera) - 11 }}
                      onMouseEnter={() => setHover(first.t.tracklet_id)}
                      onMouseLeave={() => setHover(null)}
                      onFocus={() => setHover(first.t.tracklet_id)}
                      onBlur={() => setHover(null)}
                      onClick={() => focus(first.t.tracklet_id)}
                      aria-label={`Stay ${label} on ${cameraName(s.camera)} from ${fmtDateTime(s.start)}, ${verdict}`}
                      title={`${cameraName(s.camera)}, ${fmtDateTime(s.start)} for ${fmtDuration(s.end - s.start)} (${s.items.length} tracklet${s.items.length > 1 ? "s" : ""})`}
                    >
                      <span className="traj-seq">{label}</span>
                    </button>
                  );
                })}
              </div>
              <div className="traj2-times" style={{ width }}>
                {stays.map((s, i) => (
                  <span key={s.key} className="traj2-time num" style={{ left: cx(i) }}>
                    {fmtShortTime(s.start)}
                    {i > 0 && s.start - stays[i - 1].end > 60 ? <em>{fmtDuration(s.start - stays[i - 1].end)} later</em> : null}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
        {steps.some((s) => s.move) ? (
          <ol className="handoffs" aria-label="Camera changes">
            {steps
              .filter((s) => s.move)
              .map(({ a, b, gap, newDay }, k) => {
                const tooFast = !newDay && gap <= 2;
                const classes = [hoverStay(a) || hoverStay(b) ? "lit" : null, tooFast ? "too-fast" : null].filter(Boolean).join(" ") || undefined;
                return (
                  <li key={k} className={classes}>
                    <span>{cameraName(a.camera)}</span>
                    <span className="handoff-arrow" aria-hidden="true" />
                    <span>{cameraName(b.camera)}</span>
                    <span className={tooFast ? "warn" : "muted"}>
                      {newDay
                        ? `next day, ${fmtDay(b.start)}`
                        : tooFast
                          ? `after ${fmtDuration(Math.max(0, gap))}, too fast for two different cameras (flagged)`
                          : `after ${fmtDuration(Math.max(0, gap))}`}
                    </span>
                  </li>
                );
              })}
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
