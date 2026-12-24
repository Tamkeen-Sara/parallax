import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { niceTop, siteDays } from "../analytics";
import {
  api,
  type ActivityMix,
  type AnalyticsQuery,
  type Attendance,
  type ClassKey,
  type CorridorFlows,
  type ObjectShare,
  type PhonesHeadsDown,
  type Punctuality,
  type RoomState,
  type TeacherActivity,
  type UnusualEvents,
} from "../api";
import { useSite } from "../cameras";
import { Bar, Provenance, Tile } from "../components/charts";
import { Empty, ErrorNote, Loading, PageHeader } from "../components/ui";
import { fmtDay, fmtDuration, fmtPct, fmtShortTime, humanize, useAsync } from "../util";

// Insights, classes (/insights/classes): the class based analytics of a site with a timetable
// (Phase A P2, campus set). A class is one timetable slot on one date in the cameras of its room.
// The list gives every class in the range with attendance, late arrivals, early exits and what
// students had with them; choosing one shows phones out and heads down over the class, what the
// teacher did, and who came late or left early, by pseudonymous id only. Room state, corridor
// flows, the activity mix per person and unusual events follow for the same range.
//
// These are visible activity labels, counted. Nothing here infers emotion, attention or intent.
// On a synthetic site every block says the records are invented and are not results.

interface Bundle {
  attendance: Attendance;
  punctuality: Punctuality;
  phones: PhonesHeadsDown;
  teacher: TeacherActivity;
  objects: ObjectShare;
  mix: ActivityMix;
  rooms: RoomState;
  corridor: CorridorFlows;
  unusual: UnusualEvents;
}

const ROOM_STATES = ["class_in_progress", "break", "other_activity", "empty"];

function OverClass({ series, field, label, binS }: { series: PhonesHeadsDown["rows"][number]["series"]; field: "phones" | "heads_down"; label: string; binS: number }) {
  const W = 720;
  const H = 90;
  const B = 16;
  if (series.length === 0) return <p className="muted small">No student was recorded during this class.</p>;
  const t0 = series[0].bin_start;
  const n = Math.max(...series.map((s) => Math.round((s.bin_start - t0) / binS))) + 1;
  const top = niceTop(Math.max(...series.map((s) => s.visible)));
  const bw = W / n;
  return (
    <figure className="cls-over">
      <figcaption className="small">{label}</figcaption>
      <svg viewBox={`0 0 ${W} ${H + B}`} className="an-hours" role="img" aria-label={`${label} per ${fmtDuration(binS)} bin, against the students in view`}>
        <line x1={0} x2={W} y1={H + 0.5} y2={H + 0.5} className="an-base" />
        {series.map((s) => {
          const i = Math.round((s.bin_start - t0) / binS);
          const hv = (s.visible / top) * (H - 6);
          const hc = (s[field] / top) * (H - 6);
          const text = `${fmtShortTime(s.bin_start)}: ${s[field]} of ${s.visible} students in view`;
          return (
            <g key={s.bin_start}>
              <rect x={i * bw + 1} y={H - hv} width={Math.max(1, bw - 2)} height={hv} rx={2} className="cls-visible">
                <title>{text}</title>
              </rect>
              {s[field] ? (
                <rect x={i * bw + 1} y={H - hc} width={Math.max(1, bw - 2)} height={hc} rx={2} className="an-col peak">
                  <title>{text}</title>
                </rect>
              ) : null}
            </g>
          );
        })}
        <text x={0} y={H + 13} className="an-label">
          {fmtShortTime(t0)}
        </text>
        <text x={W} y={H + 13} textAnchor="end" className="an-label">
          {fmtShortTime(t0 + n * binS)}
        </text>
      </svg>
    </figure>
  );
}

function RoomLanes({ row, lo, hi }: { row: RoomState["rows"][number]; lo: number; hi: number }) {
  const W = 720;
  const L = 16;
  const span = Math.max(1, hi - lo);
  const x = (t: number) => ((Math.min(Math.max(t, lo), hi) - lo) / span) * W;
  const states = ROOM_STATES.filter((s) => row.segments.some((g) => g.room_state === s));
  return (
    <svg viewBox={`0 0 ${W} ${states.length * (L + 6)}`} className="an-hours" role="img" aria-label={`Room state on ${row.camera_id} over the range, one lane per state`}>
      {states.map((st, i) => (
        <g key={st} transform={`translate(0, ${i * (L + 6)})`}>
          <rect x={0} y={0} width={W} height={L} className="cls-lane" />
          {row.segments
            .filter((g) => g.room_state === st && g.end > lo && g.start < hi)
            .map((g) => (
              <rect key={g.start} x={x(g.start)} y={0} width={Math.max(1, x(g.end) - x(g.start))} height={L} className={st === "class_in_progress" ? "an-col peak" : "an-col"}>
                <title>{`${humanize(st)}: ${fmtShortTime(g.start)} to ${fmtShortTime(g.end)}`}</title>
              </rect>
            ))}
          <text x={6} y={L - 4} className="cls-lane-label">
            {humanize(st)}
          </text>
        </g>
      ))}
    </svg>
  );
}

const classLabel = (c: ClassKey) => `${c.course_code} ${c.section}`;
const same = (a: ClassKey, b: ClassKey) => a.class === b.class && a.room === b.room;

export default function ClassesPage() {
  const { cameraName } = useSite();
  const cat = useAsync(() => api.analyticsCatalogue(), []);
  const tt = useAsync(() => api.timetable(), []);
  const [day, setDay] = useState("");
  const [section, setSection] = useState("");
  const [room, setRoom] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const days = useMemo(() => siteDays(cat.data?.data_from, cat.data?.data_to), [cat.data]);
  const chosen = days.find((d) => d.key === day);
  const range: AnalyticsQuery = chosen ? { ts_from: chosen.start, ts_to: chosen.end } : {};
  const cls: AnalyticsQuery = { ...range, ...(section ? { section } : {}), ...(room ? { room } : {}) };
  const ready = tt.data?.configured === true;

  const data = useAsync<Bundle | null>(
    async () => {
      if (!ready) return null;
      const [attendance, punctuality, phones, teacher, objects, mix, rooms, corridor, unusual] = await Promise.all([
        api.analytic<Attendance>("attendance", cls),
        api.analytic<Punctuality>("punctuality", cls),
        api.analytic<PhonesHeadsDown>("phones_and_heads_down", cls),
        api.analytic<TeacherActivity>("teacher_activity", cls),
        api.analytic<ObjectShare>("object_share", cls),
        api.analytic<ActivityMix>("activity_mix", range),
        api.analytic<RoomState>("room_state", range),
        api.analytic<CorridorFlows>("corridor_flows", { ...range, bin_s: 3600 }),
        api.analytic<UnusualEvents>("unusual_events", range),
      ]);
      return { attendance, punctuality, phones, teacher, objects, mix, rooms, corridor, unusual };
    },
    [ready, day, section, room, cat.data?.data_from],
  );

  const d = data.data;
  const classes = d?.attendance.rows ?? [];
  const current = classes.find((c) => c.class === picked) ?? classes[0];
  const find = <T extends ClassKey>(rows: T[] | undefined) => (current && rows ? rows.find((r) => same(r, current)) : undefined);
  const punct = find(d?.punctuality.rows);
  const phones = find(d?.phones.rows);
  const teacher = find(d?.teacher.rows);
  const late = d ? d.punctuality.rows.reduce((n, r) => n + r.late.length, 0) : 0;
  const early = d ? d.punctuality.rows.reduce((n, r) => n + r.early_exit.length, 0) : 0;
  // The busiest single class, not a sum: two classes in one room would count the same people twice.
  const present = d ? d.attendance.rows.reduce((n, r) => Math.max(n, r.peak_visible), 0) : 0;
  const lo = chosen?.start ?? cat.data?.data_from ?? 0;
  const hi = chosen?.end ?? cat.data?.data_to ?? 0;
  const synthetic = cat.data?.synthetic === true;
  const corridorHours = useMemo(() => {
    const by = new Map<number, { in: number; out: number }>();
    for (const r of d?.corridor.rows ?? []) {
      const v = by.get(r.bin_start) ?? { in: 0, out: 0 };
      by.set(r.bin_start, { in: v.in + r.in, out: v.out + r.out });
    }
    return [...by.entries()].sort((a, b) => b[1].in + b[1].out - (a[1].in + a[1].out)).slice(0, 10);
  }, [d]);
  const [allPeople, setAllPeople] = useState(false);
  const mixRows = [...(d?.mix.rows ?? [])].sort((a, b) => (b.shares.using_phone ?? 0) - (a.shares.using_phone ?? 0));

  return (
    <div className="page">
      <PageHeader
        title="Classes"
        sub="Each timetabled class in the cameras of its room: who attended, who came late or left early, and what was visible over the class. Visible activity labels are counted; nothing is read into them."
      />
      {synthetic ? (
        <p className="cls-synthetic" role="note">
          <strong>Synthetic site.</strong> These classes, people and records were invented by <code>parallax demo classes</code> to build this screen. They are
          not measurements and are never reported as results.
        </p>
      ) : null}
      {tt.error || cat.error ? <ErrorNote message={(tt.error || cat.error) as string} onRetry={tt.reload} /> : null}
      {tt.data && !tt.data.configured ? (
        <Empty title="This site has no timetable">
          Class analytics need the site's timetable and room map (<code>timetable.timetable_file</code> and <code>timetable.rooms_file</code>).
          {tt.data.error ? ` The timetable could not be read: ${tt.data.error}` : " The site wide analytics are on "}
          {tt.data.error ? null : <Link to="/insights/analytics">Analytics</Link>}.
        </Empty>
      ) : (
        <>
          <form className="panel search-form" onSubmit={(e) => e.preventDefault()} aria-label="Choose the classes">
            <label className="field">
              <span>Day</span>
              <select value={day} onChange={(e) => setDay(e.target.value)}>
                <option value="">Every day with records</option>
                {days.map((x) => (
                  <option key={x.key} value={x.key}>
                    {fmtDay(x.start + 12 * 3600)}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Section</span>
              <select value={section} onChange={(e) => setSection(e.target.value)}>
                <option value="">Every section</option>
                {(tt.data?.sections ?? []).map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Room</span>
              <select value={room} onChange={(e) => setRoom(e.target.value)}>
                <option value="">Every room</option>
                {(tt.data?.rooms ?? []).map((r) => (
                  <option key={r} value={r}>
                    {r}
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
                <Tile label="Classes" value={String(classes.length)} sub={`${classes.filter((c) => c.observed).length} with anyone seen`} />
                <Tile label="Attendance" value={String(present)} sub="head count of the busiest class: most people in view at once, teachers included" />
                <Tile label="Late arrivals" value={String(late)} sub={`first seen over ${fmtDuration(d.punctuality.late_after_seconds ?? 600)} after the start`} />
                <Tile label="Early exits" value={String(early)} sub={`last seen over ${fmtDuration(d.punctuality.early_exit_seconds ?? 600)} before the end`} />
              </div>

              <section className="panel an-block" aria-labelledby="cls-list">
                <h2 id="cls-list">Classes in this range</h2>
                {classes.length === 0 ? (
                  <p className="muted">{d.attendance.rows_note || "No timetabled class falls in this range."}</p>
                ) : (
                  <div className="table-wrap">
                    <table className="table cls-table">
                      <thead>
                        <tr>
                          <th scope="col">Class</th>
                          <th scope="col">Teacher</th>
                          <th scope="col">Room</th>
                          <th scope="col">When</th>
                          <th scope="col">Head count</th>
                          <th scope="col">Identified, 2 min or more</th>
                          <th scope="col">Late</th>
                          <th scope="col">Left early</th>
                          <th scope="col">Laptop</th>
                          <th scope="col">Bag</th>
                        </tr>
                      </thead>
                      <tbody>
                        {classes.map((c) => {
                          const p = d.punctuality.rows.find((r) => same(r, c));
                          const o = d.objects.rows.find((r) => same(r, c));
                          const on = current && same(c, current);
                          return (
                            <tr key={c.class + c.room} className={on ? "on" : ""}>
                              <td>
                                <button type="button" className="linklike" aria-pressed={on} onClick={() => setPicked(c.class)}>
                                  {classLabel(c)}
                                </button>
                                <Link className="row-sub" to={`/insights/classes/${encodeURIComponent(c.room)}/${c.start}`}>
                                  Open the class
                                </Link>
                              </td>
                              <td className="small">{c.teacher || <span className="muted">not listed</span>}</td>
                              <td>{c.room}</td>
                              <td className="num small">
                                {fmtDay(c.start)}, {fmtShortTime(c.start)} to {fmtShortTime(c.end)}
                              </td>
                              <td className="num">{c.observed ? c.peak_visible : <span className="muted">nobody seen</span>}</td>
                              <td className="num">{c.observed ? c.present : ""}</td>
                              <td className="num">{p && !p.late_ready ? <span className="muted">not yet known</span> : (p?.late.length ?? 0)}</td>
                              <td className="num">{p && !p.early_exit_ready ? <span className="muted">not yet known</span> : (p?.early_exit.length ?? 0)}</td>
                              <td className="num">{o?.laptop_share == null ? "" : fmtPct(o.laptop_share)}</td>
                              <td className="num">{o?.bag_share == null ? "" : fmtPct(o.bag_share)}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
                <Provenance source={d.attendance.source} truth={d.attendance.ground_truth} />
              </section>

              {current ? (
                <section className="panel an-block" aria-labelledby="cls-one">
                  <h2 id="cls-one">
                    {classLabel(current)}, {current.room}, {fmtDay(current.start)} {fmtShortTime(current.start)}
                  </h2>
                  <p className="small">
                    <Link to={`/insights/classes/${encodeURIComponent(current.room)}/${current.start}`}>
                      Open this class: each person's arrival, time in view, phone and writing, and a register suggestion
                    </Link>
                  </p>
                  <p className="small muted">
                    {current.course_title ? `${current.course_title}. ` : ""}
                    {current.teacher ? `Teacher: ${current.teacher}. ` : ""}
                    Cameras: {current.cameras.map(cameraName).join(", ")}. At most {current.peak_visible} people in view at once (head count);{" "}
                    {current.present} identified people in the room for at least two minutes
                    {current.brief_ids ? `, plus ${current.brief_ids} ids seen only briefly, likely the same people split by Module 2` : ""}
                    {current.unidentified_fragments ? `, plus ${current.unidentified_fragments} short tracks it could not name, not counted as people` : ""}.
                  </p>
                  {phones ? (
                    <div className="cls-pair">
                      <OverClass series={phones.series} field="phones" label={`Phones out: ${phones.phone_share == null ? "none recorded" : fmtPct(phones.phone_share, 1)} of student samples`} binS={d.phones.bin_seconds ?? 120} />
                      <OverClass series={phones.series} field="heads_down" label={`Heads down: ${phones.heads_down_share == null ? "none recorded" : fmtPct(phones.heads_down_share, 1)} of student samples`} binS={d.phones.bin_seconds ?? 120} />
                    </div>
                  ) : null}
                  <p className="small muted">The pale bar is every student in view in that bin; the dark bar is how many of them showed the activity.</p>
                  <div className="an-pair">
                    <div>
                      <h3>Teacher activity</h3>
                      <p className="small muted">
                        What the teacher was visibly doing (at the board, writing, presenting, explaining), by share of time. This is a record of
                        observed posture and action, not a judgement of teaching quality or attendance.
                      </p>
                      {teacher && teacher.samples ? (
                        <table className="table">
                          <tbody>
                            {Object.entries(teacher.shares)
                              .sort((a, b) => b[1] - a[1])
                              .map(([k, v]) => (
                                <tr key={k}>
                                  <td>{humanize(k)}</td>
                                  <td className="num">
                                    <Bar value={v} max={1} label={fmtPct(v)} /> {fmtPct(v)}
                                  </td>
                                </tr>
                              ))}
                          </tbody>
                        </table>
                      ) : (
                        <p className="muted small">{teacher?.shares_note || "No teacher was recorded during this class."}</p>
                      )}
                    </div>
                    <div>
                      <h3>Late and early</h3>
                      <p className="small">
                        <strong>Late:</strong>{" "}
                        {punct && !punct.late_ready ? "not yet known: the footage does not reach this class's own start" : punct?.late.length ? punct.late.join(", ") : "nobody"}
                      </p>
                      <p className="small">
                        <strong>Left early:</strong>{" "}
                        {punct && !punct.early_exit_ready ? "not yet known: the footage has not reached this class's end yet" : punct?.early_exit.length ? punct.early_exit.join(", ") : "nobody"}
                      </p>
                      <p className="small muted">Pseudonymous ids only; roll numbers are never involved.</p>
                    </div>
                  </div>
                  <Provenance source={d.phones.source} truth={d.phones.ground_truth} />
                </section>
              ) : null}

              <section className="panel an-block" aria-labelledby="cls-rooms">
                <h2 id="cls-rooms">{d.rooms.title}</h2>
                {d.rooms.rows.length === 0 ? (
                  <p className="muted">No room state was recorded in this range.</p>
                ) : (
                  d.rooms.rows.map((r) => (
                    <div key={r.camera_id} className="cls-room">
                      <h3>
                        {cameraName(r.camera_id)}{" "}
                        <span className="small muted">
                          {r.agrees_with_timetable == null ? r.agrees_note : `agrees with the timetable ${fmtPct(r.agrees_with_timetable)} of the time`}
                        </span>
                      </h3>
                      <RoomLanes row={r} lo={lo} hi={hi} />
                    </div>
                  ))
                )}
                <Provenance source={d.rooms.source} truth={d.rooms.ground_truth} />
              </section>

              <div className="an-pair">
                <section className="panel an-block" aria-labelledby="cls-corridor">
                  <h2 id="cls-corridor">{d.corridor.title}</h2>
                  {d.corridor.rows.length === 0 ? (
                    <p className="muted">{d.corridor.rows_note || "No passages in this range."}</p>
                  ) : (
                    <table className="table">
                      <caption className="small muted">The ten busiest hours</caption>
                      <thead>
                        <tr>
                          <th scope="col">Hour</th>
                          <th scope="col">In</th>
                          <th scope="col">Out</th>
                        </tr>
                      </thead>
                      <tbody>
                        {corridorHours.map(([t, v]) => (
                          <tr key={t}>
                            <td className="num small">
                              {fmtDay(t)} {fmtShortTime(t)}
                            </td>
                            <td className="num">{v.in}</td>
                            <td className="num">{v.out}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                  <Provenance source={d.corridor.source} truth={d.corridor.ground_truth} />
                </section>
                <section className="panel an-block" aria-labelledby="cls-unusual">
                  <h2 id="cls-unusual">{d.unusual.title}</h2>
                  {d.unusual.rows.length === 0 ? (
                    <p className="muted">Nothing unusual in this range.</p>
                  ) : (
                    <table className="table">
                      <thead>
                        <tr>
                          <th scope="col">Camera</th>
                          <th scope="col">Week</th>
                          <th scope="col">What</th>
                        </tr>
                      </thead>
                      <tbody>
                        {d.unusual.rows.map((r) => (
                          <tr key={r.camera_id + r.week}>
                            <td>{cameraName(r.camera_id)}</td>
                            <td className="num">{r.week}</td>
                            <td className="small">
                              {[...Object.entries(r.events), ...Object.entries(r.notable)].map(([k, n]) => `${humanize(k)} ${n}`).join(", ")}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                  <Provenance source={d.unusual.source} truth={d.unusual.ground_truth} />
                </section>
              </div>

              <section className="panel an-block" aria-labelledby="cls-mix">
                <h2 id="cls-mix">{d.mix.title}</h2>
                <p className="small muted">Share of each student's samples per activity, most phone use first. Students only.</p>
                {mixRows.length === 0 ? (
                  <p className="muted">No student samples in this range.</p>
                ) : (
                  <div className="table-wrap">
                    <table className="table">
                      <thead>
                        <tr>
                          <th scope="col">Person</th>
                          <th scope="col">Samples</th>
                          <th scope="col">Phone</th>
                          <th scope="col">Head down</th>
                          <th scope="col">Writing</th>
                          <th scope="col">Reading</th>
                          <th scope="col">Laptop</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(allPeople ? mixRows : mixRows.slice(0, 10)).map((r) => (
                          <tr key={r.person}>
                            <td>{r.person}</td>
                            <td className="num">{r.samples}</td>
                            {["using_phone", "head_down", "writing", "reading", "using_laptop"].map((k) => (
                              <td key={k} className="num">
                                {fmtPct(r.shares[k] ?? 0)}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {mixRows.length > 10 ? (
                  <button type="button" className="btn btn-small btn-quiet" onClick={() => setAllPeople(!allPeople)}>
                    {allPeople ? "Show ten" : `Show all ${mixRows.length} students`}
                  </button>
                ) : null}
                <Provenance source={d.mix.source} truth={d.mix.ground_truth} />
              </section>
            </>
          )}
        </>
      )}
    </div>
  );
}
