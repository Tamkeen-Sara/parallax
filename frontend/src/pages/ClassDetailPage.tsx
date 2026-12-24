import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type ClassDetail, type ClassMode, type ClassPerson } from "../api";
import { useSite } from "../cameras";
import { Tile } from "../components/charts";
import { AsyncBlock, Empty, GidChip, PageHeader } from "../components/ui";
import { fmtDay, fmtDuration, fmtPct, fmtShortTime, fmtTime, humanize, useAsync } from "../util";

// One class in detail: every person seen in the room, when they came and went, what the camera saw
// them doing, and a rule based suggestion for the register that the operator decides on.

const ADVICE: Record<ClassPerson["recommendation"], string> = {
  present: "Mark present",
  review: "Check first",
  ignore: "Brief id",
};

function OverTheClass({ d }: { d: ClassDetail }) {
  const W = 720;
  const H = 110;
  const B = 18;
  if (d.series.length === 0) return <p className="muted small">No student behaviour was recorded during this class yet.</p>;
  const n = Math.max(1, Math.ceil((d.end - d.start) / d.bin_seconds));
  const top = Math.max(1, ...d.series.map((s) => s.seen));
  const bw = W / n;
  const y = (v: number) => (v / top) * (H - 6);
  return (
    <figure className="cls-over">
      <figcaption className="small">
        Students in view per {fmtDuration(d.bin_seconds)} (light), of whom on task (dark), with phones out marked in red
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H + B}`} className="an-hours" role="img" aria-label="Students in view, on task and with phones over the class">
        <line x1={0} x2={W} y1={H + 0.5} y2={H + 0.5} className="an-base" />
        {d.series.map((s) => {
          const i = Math.round((s.bin_start - d.start) / d.bin_seconds);
          const text = `${fmtShortTime(s.bin_start)}: ${s.seen} in view, ${s.on_task} on task, ${s.phones} with a phone, ${s.writing} writing`;
          return (
            <g key={s.bin_start}>
              <title>{text}</title>
              <rect x={i * bw + 1} y={H - y(s.seen)} width={Math.max(1, bw - 2)} height={y(s.seen)} rx={2} className="cls-visible" />
              <rect x={i * bw + 1} y={H - y(s.on_task)} width={Math.max(1, bw - 2)} height={y(s.on_task)} rx={2} className="an-col" />
              {s.phones ? <rect x={i * bw + 1} y={H - y(s.phones)} width={Math.max(1, bw - 2)} height={Math.max(2, y(s.phones))} rx={2} className="an-col peak" /> : null}
            </g>
          );
        })}
        <text x={0} y={H + B - 3} className="an-tick">
          {fmtShortTime(d.start)}
        </text>
        <text x={W} y={H + B - 3} textAnchor="end" className="an-tick">
          {fmtShortTime(d.end)}
        </text>
      </svg>
    </figure>
  );
}

function registerCsv(d: ClassDetail): string {
  const head = ["person", "name", "role", "first_seen", "last_seen", "minutes_in_view", "late", "left_early", "suggestion", "reason"];
  const rows = d.rows.map((r) => [
    r.person,
    r.name ?? "",
    r.role ?? "",
    fmtTime(r.first_seen),
    fmtTime(r.last_seen),
    (r.time_in_s / 60).toFixed(1),
    r.late ? "yes" : "no",
    r.left_early ? "yes" : "no",
    ADVICE[r.recommendation],
    r.recommendation_reason,
  ]);
  return [head, ...rows].map((row) => row.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n");
}

const PHONE_RULE: Record<ClassMode["mode"], string> = {
  lecture: "a phone out raises a low alert",
  closed_book: "a phone out raises a high alert",
  open_book: "phones are allowed, so no phone alert is raised",
};

// What the class is running. A person sets it: the footage can suggest that a written test is under
// way, but it cannot tell a closed-book quiz from an open-book one, so the suggestion is never applied
// on its own.
function ModePanel({ d }: { d: ClassDetail }) {
  const [mode, setMode] = useState<ClassMode>(d.mode);
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const save = (m: ClassMode["mode"]) => {
    setSaving(true);
    setErr(null);
    api
      .setClassMode(d.room, d.start, m)
      .then(setMode)
      .catch((e) => setErr(String(e?.message ?? e)))
      .finally(() => setSaving(false));
  };
  const s = d.mode_suggestion;
  return (
    <section className="panel an-block">
      <div className="panel-head-row">
        <h2>What this class is running</h2>
        <label className="small">
          <select value={mode.mode} disabled={saving} onChange={(e) => save(e.target.value as ClassMode["mode"])}>
            {(Object.keys(d.mode_labels) as ClassMode["mode"][]).map((m) => (
              <option key={m} value={m}>
                {d.mode_labels[m]}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p className="small">
        {d.mode_labels[mode.mode]}: {PHONE_RULE[mode.mode]}.{" "}
        <span className="muted">{mode.set_by ? `Set by ${mode.set_by}.` : "Not set yet, so the class counts as a lecture."}</span>
      </p>
      {s && mode.mode !== s.mode && !mode.set_by ? (
        <p className="small" role="status">
          <strong>Suggestion from the footage:</strong> {s.reason}{" "}
          <button type="button" className="linklike" onClick={() => save("closed_book")}>
            Mark as a closed-book quiz or exam
          </button>{" "}
          <button type="button" className="linklike" onClick={() => save("open_book")}>
            Mark as open book
          </button>
        </p>
      ) : null}
      {err ? <p className="small" role="alert">{err}</p> : null}
    </section>
  );
}

export default function ClassDetailPage() {
  const { room = "", start = "" } = useParams();
  const state = useAsync(() => api.classDetail(room, Number(start)), [room, start]);
  const { cameraName } = useSite();
  const [showBrief, setShowBrief] = useState(false);

  return (
    <div className="page">
      <PageHeader
        title="Class"
        sub={
          <>
            <Link to="/insights/classes">All classes</Link>
          </>
        }
      />
      <AsyncBlock state={state} empty={<Empty title="No timetabled class was found here." />} isEmpty={(d) => !d}>
        {(d) => <Detail d={d} cameraName={cameraName} showBrief={showBrief} setShowBrief={setShowBrief} />}
      </AsyncBlock>
    </div>
  );
}

function Detail({ d, cameraName, showBrief, setShowBrief }: { d: ClassDetail; cameraName: (c: string) => string; showBrief: boolean; setShowBrief: (v: boolean) => void }) {
  const rows = useMemo(() => d.rows.filter((r) => showBrief || r.recommendation !== "ignore"), [d.rows, showBrief]);
  const download = () => {
    const blob = new Blob([registerCsv(d)], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `register_${d.course_code}_${d.section}_${fmtDay(d.start)}.csv`.replace(/\s+/g, "_");
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const teacherNames = d.rows.filter((r) => r.role === "teacher").map((r) => (r.name ? `${r.name} (${r.person})` : r.person));
  return (
    <>
      <section className="panel an-block">
        <h2>
          {d.course_code} {d.section}
          {d.course_title ? `, ${d.course_title}` : ""}
        </h2>
        <p className="small muted">
          {d.room}, {fmtDay(d.start)} {fmtShortTime(d.start)} to {fmtShortTime(d.end)}. Cameras: {d.cameras.map(cameraName).join(", ")}.
          {d.teacher ? ` Timetabled teacher: ${d.teacher}.` : ""}
          {teacherNames.length ? ` Seen teaching: ${teacherNames.join(", ")}.` : ""}
          {d.observed_from != null && d.observed_to != null
            ? ` Footage of this room covers ${fmtShortTime(d.observed_from)} to ${fmtShortTime(d.observed_to)} of the class so far.`
            : " Nobody has been seen in this room during the class yet."}
        </p>
      </section>

      <ModePanel d={d} />

      <ClassAlerts d={d} />

      <div className="an-tiles">
        <Tile label="Head count" value={String(d.head_count)} sub="most people in view at once, teacher included" />
        <Tile label="Suggested present" value={String(d.suggest_present)} sub={`in view for at least half the observed class; ${d.suggest_review} more to check`} />
        <Tile
          label="On task"
          value={d.students_with_samples ? `${d.on_task_students} of ${d.students_with_samples}` : "none yet"}
          sub="students on task in at least half their samples"
        />
        <Tile label="Phones out" value={d.phone_share == null ? "none yet" : fmtPct(d.phone_share, 1)} sub={`of student samples; writing ${d.writing_share == null ? "n/a" : fmtPct(d.writing_share, 1)}`} />
      </div>

      <section className="panel an-block">
        <h2>Over the class</h2>
        <OverTheClass d={d} />
        {Object.keys(d.teacher_activity_shares).length ? (
          <p className="small">
            Teacher:{" "}
            {Object.entries(d.teacher_activity_shares)
              .sort((a, b) => b[1] - a[1])
              .map(([k, v]) => `${humanize(k)} ${fmtPct(v)}`)
              .join(", ")}
            .
          </p>
        ) : null}
        <p className="small muted">
          "On task" only describes what the camera saw: a sample is off task when the person was using a phone, had their head down or was talking (
          {d.off_task_activities.map(humanize).join(", ")}), and on task otherwise. It says nothing about what anyone was thinking. Behaviour comes from
          the Qwen3-VL labeller sampling each person every few minutes on the lab machine, so short moments can be missed.
        </p>
      </section>

      <section className="panel an-block">
        <div className="panel-head-row">
          <h2>People in the room</h2>
          <span className="small">
            <label>
              <input type="checkbox" checked={showBrief} onChange={(e) => setShowBrief(e.target.checked)} /> Show the {d.brief_ids} ids seen under{" "}
              {fmtDuration(d.min_presence_seconds)}
            </label>{" "}
            <button type="button" className="btn" onClick={download}>
              Download register (CSV)
            </button>
          </span>
        </div>
        <p className="small muted">
          The suggestion is a rule, not a decision: mark present when the person was in view for at least half of the observed class and neither arrived
          over {fmtDuration(d.late_after_seconds)} late nor left over {fmtDuration(d.early_exit_seconds)} early; check the rest yourself. Ids seen for under{" "}
          {fmtDuration(d.min_presence_seconds)} are usually pieces of another person that Module 2 split off, and are hidden by default.
          {!d.early_exit_ready ? " The class has not been watched to its end yet, so nobody is called an early leaver." : ""}
        </p>
        {rows.length === 0 ? (
          <Empty title="Nobody identified in this class yet." />
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Person</th>
                  <th scope="col">Role</th>
                  <th scope="col">Arrived</th>
                  <th scope="col">Last seen</th>
                  <th scope="col">In view</th>
                  <th scope="col">Phone</th>
                  <th scope="col">Writing</th>
                  <th scope="col">On task</th>
                  <th scope="col">Sitting</th>
                  <th scope="col">Objects</th>
                  <th scope="col">Suggestion</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.person}>
                    <td>
                      <GidChip gid={r.person} />
                      {r.name ? <span className="row-sub">{r.name}</span> : null}
                    </td>
                    <td className="small">{r.role ? humanize(r.role) : <span className="muted">not labelled</span>}</td>
                    <td className="num small">
                      {fmtShortTime(r.first_seen)}
                      {r.late ? <span className="row-sub">late</span> : null}
                    </td>
                    <td className="num small">
                      {fmtShortTime(r.last_seen)}
                      {r.left_early ? <span className="row-sub">left early</span> : null}
                    </td>
                    <td className="num small">
                      {fmtDuration(r.time_in_s)}
                      {r.observed_share != null ? <span className="row-sub">{fmtPct(r.observed_share)} of the class</span> : null}
                    </td>
                    <td className="num">{r.role === "student" && r.samples ? fmtPct(r.activity_shares.using_phone ?? 0) : ""}</td>
                    <td className="num">{r.role === "student" && r.samples ? fmtPct(r.activity_shares.writing ?? 0) : ""}</td>
                    <td className="num">{r.on_task_share == null ? <span className="muted small">no samples</span> : fmtPct(r.on_task_share)}</td>
                    <td className="num">{r.samples ? fmtPct(r.posture_shares.sitting ?? 0) : ""}</td>
                    <td className="small">{r.objects.map(humanize).join(", ")}</td>
                    <td className="small" title={r.recommendation_reason}>
                      <strong>{ADVICE[r.recommendation]}</strong>
                      <span className="row-sub">{r.recommendation_reason}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}

/** The alerts raised in this room during the class: phone use, crowding, falls and left bags. */
function ClassAlerts({ d }: { d: ClassDetail }) {
  const rows = d.alerts ?? [];
  const phones = rows.filter((a) => a.kind === "phone_use").length;
  const crowd = rows.filter((a) => a.kind === "crowding").length;
  return (
    <section className="panel an-block" aria-labelledby="cls-alerts">
      <h2 id="cls-alerts">Alerts in this class</h2>
      <p className="muted">
        {rows.length === 0
          ? "No alert was raised in this room during the class."
          : `${phones} phone use, ${crowd} crowding and ${rows.length - phones - crowd} other. Phone use is the vision model's reading, confirmed by a second look.`}
      </p>
      {rows.length > 0 && (
        <table className="table">
          <thead>
            <tr>
              <th>Time</th>
              <th>Alert</th>
              <th>Camera</th>
              <th>Severity</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((a) => (
              <tr key={a.event_id}>
                <td>{fmtShortTime(a.ts)}</td>
                <td>
                  <Link to={`/investigate/events/${encodeURIComponent(a.event_id)}`}>{humanize(a.kind)}</Link>
                </td>
                <td>{a.camera_id}</td>
                <td>{humanize(a.severity)}</td>
                <td>{humanize(a.status)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
