import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  api,
  type AlertSummary,
  type Attendance,
  type Case,
  type ClassDetail,
  type ClassKey,
  type ParallaxEvent,
  type PhonesHeadsDown,
  type SiteAlert,
} from "../api";
import { useSite } from "../cameras";

// The dashboards that open the Insights, Monitor and Investigate areas. Every chart is plain SVG
// drawn from data the server already serves, and every number that comes from the vision model's
// behaviour labels says so, because those labels are a model's reading and not ground truth.

/** Reads a promise and returns null on any failure, so one missing endpoint never blanks a page. */
const read = async <T,>(p: Promise<T>): Promise<T | null> => {
  try {
    return await p;
  } catch {
    return null;
  }
};

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "No reading" : `${Math.round(v * 100)}%`);

interface Bar {
  label: string;
  value: number;
  /** An optional second value drawn stacked after the first, for a share and its remainder. */
  rest?: number;
  title?: string;
}

/**
 * A horizontal bar chart in plain SVG. The x axis runs from zero to the largest value (or to one
 * for shares), with its label under the chart; each bar is labelled on the left with its category.
 */
export function BarChart({ bars, xLabel, share = false, restLabel, valueLabel }: { bars: Bar[]; xLabel: string; share?: boolean; restLabel?: string; valueLabel?: string }) {
  if (bars.length === 0) return <p className="muted">Nothing to chart for this selection.</p>;
  const rowH = 22;
  const left = 150;
  const width = 560;
  const plotW = width - left - 60;
  const max = share ? 1 : Math.max(1, ...bars.map((b) => b.value + (b.rest ?? 0)));
  const height = bars.length * rowH + 44;
  const ticks = share ? [0, 0.25, 0.5, 0.75, 1] : [0, max / 2, max].map((t) => Math.round(t));
  const x = (v: number) => left + (v / max) * plotW;
  const fmt = (v: number) => (share ? `${Math.round(v * 100)}%` : String(Math.round(v)));
  return (
    <figure style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${width} ${height}`} width="100%" role="img" aria-label={xLabel} style={{ maxWidth: width, display: "block" }}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={4} y2={bars.length * rowH + 6} stroke="var(--grey-soft)" />
            <text x={x(t)} y={bars.length * rowH + 20} fontSize={11} textAnchor="middle" fill="var(--muted)">
              {fmt(t)}
            </text>
          </g>
        ))}
        {bars.map((b, i) => {
          const y = 6 + i * rowH;
          return (
            <g key={`${b.label}-${i}`}>
              <title>{b.title ?? `${b.label}: ${fmt(b.value)}`}</title>
              <text x={left - 8} y={y + 12} fontSize={12} textAnchor="end" fill="var(--ink-2)">
                {b.label.length > 22 ? `${b.label.slice(0, 21)}.` : b.label}
              </text>
              <rect x={left} y={y + 2} width={Math.max(0, x(b.value) - left)} height={rowH - 8} rx={2} fill="var(--accent)" />
              {b.rest !== undefined ? (
                <rect x={x(b.value)} y={y + 2} width={Math.max(0, x(b.value + b.rest) - x(b.value))} height={rowH - 8} rx={2} fill="var(--amber)" />
              ) : null}
              <text x={x(b.value + (b.rest ?? 0)) + 6} y={y + 12} fontSize={11} fill="var(--muted)">
                {fmt(b.value)}
              </text>
            </g>
          );
        })}
        <text x={left + plotW / 2} y={height - 4} fontSize={11} textAnchor="middle" fill="var(--muted)">
          {xLabel}
        </text>
      </svg>
      {restLabel ? (
        <figcaption className="muted" style={{ fontSize: 12, display: "flex", gap: 14 }}>
          <span>
            <span style={{ display: "inline-block", width: 10, height: 10, background: "var(--accent)", marginRight: 4 }} />
            {valueLabel ?? "Value"}
          </span>
          <span>
            <span style={{ display: "inline-block", width: 10, height: 10, background: "var(--amber)", marginRight: 4 }} />
            {restLabel}
          </span>
        </figcaption>
      ) : null}
    </figure>
  );
}

function Tile({ label, value, note, to }: { label: string; value: string; note?: string; to?: string }) {
  const body = (
    <>
      <span className="area-stat-value num">{value}</span>
      <span className="area-stat-label">{label}</span>
      {note ? <span className="muted" style={{ fontSize: 11 }}>{note}</span> : null}
    </>
  );
  return to ? (
    <Link to={to} className="area-stat">
      {body}
    </Link>
  ) : (
    <div className="area-stat">{body}</div>
  );
}

function Panel({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <section className="panel" style={{ marginBottom: 16 }}>
      <h2 style={{ marginTop: 0, fontSize: 16 }}>{title}</h2>
      {note ? <p className="muted" style={{ fontSize: 12, marginTop: 0 }}>{note}</p> : null}
      {children}
    </section>
  );
}

const MODEL_NOTE = "Model reading: from the vision model's behaviour labels, not ground truth.";

const classKeyOf = (c: ClassKey) => `${c.room}|${c.start}`;
const classLabel = (c: ClassKey) => `${c.course_code || c.class} ${c.section}`.trim();

/** The Insights dashboard: classes filtered by course, teacher and room, with tiles and charts. */
export function InsightsDashboard() {
  const [att, setAtt] = useState<Attendance | null | undefined>(undefined);
  const [phones, setPhones] = useState<PhonesHeadsDown | null>(null);
  const [events, setEvents] = useState<ParallaxEvent[]>([]);
  const [details, setDetails] = useState<Record<string, ClassDetail | null>>({});
  const [course, setCourse] = useState("");
  const [teacher, setTeacher] = useState("");
  const [room, setRoom] = useState("");

  useEffect(() => {
    let live = true;
    void (async () => {
      const tt = await read(api.timetable());
      if (!tt?.configured) {
        if (live) setAtt(null);
        return;
      }
      const [a, p, ev] = await Promise.all([
        read(api.analytic<Attendance>("attendance")),
        read(api.analytic<PhonesHeadsDown>("phones_and_heads_down")),
        read(api.events({ limit: 2000 })),
      ]);
      if (!live) return;
      setAtt(a);
      setPhones(p);
      setEvents(ev ?? []);
    })();
    return () => {
      live = false;
    };
  }, []);

  const all = att?.rows ?? [];
  const courses = useMemo(() => [...new Set(all.map(classLabel))].sort(), [all]);
  const teachers = useMemo(() => [...new Set(all.map((c) => c.teacher).filter((t): t is string => !!t))].sort(), [all]);
  const rooms = useMemo(() => [...new Set(all.map((c) => c.room))].sort(), [all]);
  const rows = all.filter((c) => (!course || classLabel(c) === course) && (!teacher || c.teacher === teacher) && (!room || c.room === room));

  // The on-task share is only in the per class detail, so it is read for the classes in view, at
  // most a screenful, and kept so that changing a filter back does not read them again.
  const wanted = rows.filter((c) => c.observed).slice(0, 30);
  const wantedKey = wanted.map(classKeyOf).join(",");
  useEffect(() => {
    let live = true;
    const missing = wanted.filter((c) => !(classKeyOf(c) in details));
    if (missing.length === 0) return;
    void Promise.all(missing.map((c) => read(api.classDetail(c.room, c.start)).then((d) => [classKeyOf(c), d] as const))).then((got) => {
      if (live) setDetails((old) => ({ ...old, ...Object.fromEntries(got) }));
    });
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wantedKey]);

  if (att === undefined) return <div className="area-stats"><div className="area-stat skeleton" /><div className="area-stat skeleton" /></div>;
  if (att === null) return <p className="muted">Class analytics need a timetable for this site, and none is configured or it could not be read.</p>;

  const phoneOf = (c: ClassKey) => phones?.rows.find((r) => r.room === c.room && r.start === c.start);
  const busiest = rows.reduce<(typeof rows)[number] | null>((b, c) => (!b || c.peak_visible > b.peak_visible ? c : b), null);
  const identified = rows.reduce((n, c) => n + c.present, 0);
  const inClass = (e: ParallaxEvent, c: ClassKey) => c.cameras.includes(e.camera_id) && e.ts_start >= c.start && e.ts_start <= c.end;
  const phoneAlerts = events.filter((e) => e.kind === "phone_use" && rows.some((c) => inClass(e, c))).length;
  const crowdAlerts = events.filter((e) => e.kind === "crowding" && rows.some((c) => inClass(e, c))).length;
  const withDetail = wanted.map((c) => ({ c, d: details[classKeyOf(c)] })).filter((x) => x.d && x.d.on_task_share !== null);
  // The overall on-task share weights each class by the students it sampled, so a big class counts more.
  const weight = withDetail.reduce((n, x) => n + Math.max(1, x.d!.students_with_samples), 0);
  const onTask = weight ? withDetail.reduce((n, x) => n + (x.d!.on_task_share ?? 0) * Math.max(1, x.d!.students_with_samples), 0) / weight : null;
  const chartRows = rows.slice(0, 30);

  return (
    <div className="dashboard" style={{ marginBottom: 20 }}>
      <div className="toolbar" style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 12 }}>
        <label>
          Class{" "}
          <select value={course} onChange={(e) => setCourse(e.target.value)}>
            <option value="">All classes</option>
            {courses.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
        <label>
          Teacher{" "}
          <select value={teacher} onChange={(e) => setTeacher(e.target.value)}>
            <option value="">All teachers</option>
            {teachers.map((t) => (
              <option key={t}>{t}</option>
            ))}
          </select>
        </label>
        <label>
          Room{" "}
          <select value={room} onChange={(e) => setRoom(e.target.value)}>
            <option value="">All rooms</option>
            {rooms.map((r) => (
              <option key={r}>{r}</option>
            ))}
          </select>
        </label>
      </div>
      <div className="area-stats" aria-label="Class summary">
        <Tile label="Classes in range" value={String(rows.length)} note={`${rows.filter((c) => c.observed).length} with footage`} to="/insights/classes" />
        <Tile label="Peak head count, busiest class" value={busiest ? String(busiest.peak_visible) : "No reading"} note={busiest ? `${classLabel(busiest)}, room ${busiest.room}` : undefined} />
        <Tile label="Identified people" value={String(identified)} note="Summed over classes; one person in two classes counts twice" />
        <Tile label="Phone alerts" value={String(phoneAlerts)} note="Model reading" to="/monitor/alerts" />
        <Tile label="Crowding alerts" value={String(crowdAlerts)} to="/monitor/alerts" />
        <Tile label="Class time on task" value={pct(onTask)} note={withDetail.length ? `Model reading, ${withDetail.length} classes` : "Model reading"} />
      </div>
      {rows.length > chartRows.length ? <p className="muted">The charts show the first {chartRows.length} of {rows.length} classes; narrow the filters to see the rest.</p> : null}
      <Panel title="On task versus off task, per class" note={MODEL_NOTE}>
        <BarChart
          share
          xLabel="Share of student samples"
          valueLabel="On task"
          restLabel="Off task"
          bars={withDetail.map(({ c, d }) => ({ label: classLabel(c), value: d!.on_task_share ?? 0, rest: 1 - (d!.on_task_share ?? 0) }))}
        />
      </Panel>
      <Panel title="Phone use, per class" note={MODEL_NOTE}>
        <BarChart
          share
          xLabel="Share of visible people with a phone out"
          bars={chartRows.flatMap((c) => {
            const p = phoneOf(c);
            return p && p.phone_share !== null ? [{ label: classLabel(c), value: p.phone_share }] : [];
          })}
        />
      </Panel>
      <Panel title="Peak head count, per class" note="People detected at once at the busiest moment of each class.">
        <BarChart xLabel="People" bars={chartRows.filter((c) => c.observed).map((c) => ({ label: classLabel(c), value: c.peak_visible, title: `${classLabel(c)} in ${c.room}: ${c.peak_visible}` }))} />
      </Panel>
    </div>
  );
}

const countBy = <T,>(items: T[], key: (t: T) => string) => {
  const m = new Map<string, number>();
  for (const it of items) m.set(key(it), (m.get(key(it)) ?? 0) + 1);
  return [...m.entries()].sort((a, b) => b[1] - a[1]).map(([label, value]) => ({ label, value }));
};

/** What an alert is about: the event kind for an anomaly alert (phone_use, crowding, fall), else its rule kind. */
const alertKind = (a: SiteAlert) => {
  const k = a.facts?.["event_kind"] ?? a.facts?.["kind"];
  return typeof k === "string" ? k : a.kind;
};

/** The Monitor dashboard: open alerts by kind and severity, and events per kind and camera. */
export function MonitorDashboard() {
  const { cameraName } = useSite();
  const [sum, setSum] = useState<AlertSummary | null>(null);
  const [alerts, setAlerts] = useState<SiteAlert[] | null>(null);
  const [events, setEvents] = useState<ParallaxEvent[] | null>(null);
  useEffect(() => {
    let live = true;
    void Promise.all([read(api.alertSummary()), read(api.alerts({ limit: 1000 })), read(api.events({ limit: 2000 }))]).then(([s, a, e]) => {
      if (!live) return;
      setSum(s);
      setAlerts(a ?? []);
      setEvents(e ?? []);
    });
    return () => {
      live = false;
    };
  }, []);
  if (alerts === null || events === null) return null;
  const kinds = countBy(events, (e) => e.kind);
  const phone = events.filter((e) => e.kind === "phone_use").length;
  const crowd = events.filter((e) => e.kind === "crowding").length;
  return (
    <div className="dashboard" style={{ marginBottom: 20 }}>
      <div className="area-stats">
        <Tile label="Phone use events" value={String(phone)} note="Model reading" to="/monitor/alerts" />
        <Tile label="Crowding events" value={String(crowd)} to="/monitor/alerts" />
        <Tile label="Alerts recorded" value={alerts.length >= 1000 ? "1000+" : String(alerts.length)} to="/monitor/alerts" />
      </div>
      <Panel title="Events by kind" note="Phone use comes from the vision model's reading of each person; crowding from the head count against the room capacity.">
        <BarChart xLabel="Events" bars={kinds} />
      </Panel>
      <Panel title="Alerts by kind">
        <BarChart xLabel="Alerts" bars={countBy(alerts, alertKind)} />
      </Panel>
      {sum ? (
        <Panel title="Open alerts by severity">
          <BarChart xLabel="Open alerts" bars={Object.entries(sum.open_by_severity).map(([label, v]) => ({ label, value: v ?? 0 }))} />
        </Panel>
      ) : null}
      <Panel title="Phone use and crowding events per camera">
        <BarChart
          xLabel="Events"
          valueLabel="Phone use"
          restLabel="Crowding"
          bars={countBy(events.filter((e) => e.kind === "phone_use" || e.kind === "crowding"), (e) => e.camera_id).map(({ label }) => ({
            label: cameraName(label),
            value: events.filter((e) => e.camera_id === label && e.kind === "phone_use").length,
            rest: events.filter((e) => e.camera_id === label && e.kind === "crowding").length,
          }))}
        />
      </Panel>
    </div>
  );
}

/** The Investigate dashboard: cases by status and verdict, and recent events by kind. */
export function InvestigateDashboard() {
  const [cases, setCases] = useState<Case[] | null>(null);
  const [events, setEvents] = useState<ParallaxEvent[] | null>(null);
  useEffect(() => {
    let live = true;
    void Promise.all([read(api.cases(500)), read(api.events({ limit: 500 }))]).then(([c, e]) => {
      if (!live) return;
      setCases(c ?? []);
      setEvents(e ?? []);
    });
    return () => {
      live = false;
    };
  }, []);
  if (cases === null || events === null) return null;
  const open = cases.filter((c) => c.closed_at === null).length;
  return (
    <div className="dashboard" style={{ marginBottom: 20 }}>
      <div className="area-stats">
        <Tile label="Open cases" value={String(open)} to="/investigate/cases" />
        <Tile label="Closed cases" value={String(cases.length - open)} to="/investigate/cases" />
      </div>
      <Panel title="Cases by verdict" note="Verdicts from the reasoning agent; a case opened while no local model was reachable is marked scripted and is not an agent result.">
        <BarChart xLabel="Cases" bars={countBy(cases, (c) => (c.closed_at === null ? "open" : c.verdict ?? "no verdict"))} />
      </Panel>
      <Panel title="Recent events by kind" note={`The latest ${events.length} events.`}>
        <BarChart xLabel="Events" bars={countBy(events, (e) => e.kind)} />
      </Panel>
      <Panel title="Recent events by status">
        <BarChart xLabel="Events" bars={countBy(events, (e) => e.status)} />
      </Panel>
    </div>
  );
}
