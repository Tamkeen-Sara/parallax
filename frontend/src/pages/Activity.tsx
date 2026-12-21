import { useMemo, useState } from "react";
import { api, type ActivitySummary } from "../api";
import { useSite } from "../cameras";
import { Bar, Tile } from "../components/charts";
import { AsyncBlock, Empty, GidChip, Lightbox, PageHeader, Thumb } from "../components/ui";
import { useLiveTopic } from "../useLive";
import { fmtDateTime, fmtDay, fmtShortTime, fmtTime, useAsync } from "../util";

const key = (a: ActivitySummary) => `${a.camera_id}:${a.window_start}`;

const SHOWN_CAMERAS = 8;

function Summary({ data, cameraName }: { data: ActivitySummary[]; cameraName: (id: string) => string }) {
  const byCamera = useMemo(() => {
    const m = new Map<string, { persons: number; events: number }>();
    for (const a of data) {
      const row = m.get(a.camera_id) ?? { persons: 0, events: 0 };
      row.persons += a.persons;
      row.events += a.events;
      m.set(a.camera_id, row);
    }
    return [...m.entries()].map(([camera_id, v]) => ({ camera_id, ...v })).sort((a, b) => b.persons - a.persons);
  }, [data]);
  if (data.length === 0) return null;
  const persons = data.reduce((s, a) => s + a.persons, 0);
  const events = data.reduce((s, a) => s + a.events, 0);
  const busiest = byCamera[0];
  const top = Math.max(1, ...byCamera.map((c) => c.persons));
  return (
    <section aria-label="Activity summary for this range">
      <div className="an-tiles">
        <Tile label="Windows" value={String(data.length)} sub="five-minute summaries in this range" />
        <Tile label="People" value={String(persons)} sub="counted across every window, not distinct people" />
        <Tile label="Events" value={String(events)} sub="flagged in these windows" />
        <Tile label="Busiest camera" value={busiest ? cameraName(busiest.camera_id) : "none"} sub={busiest ? `${busiest.persons} people` : ""} />
      </div>
      {byCamera.length > 1 ? (
        <ul className="plain-list an-cam-bars">
          {byCamera.slice(0, SHOWN_CAMERAS).map((c) => (
            <li key={c.camera_id} className="row-between">
              <span className="small">{cameraName(c.camera_id)}</span>
              <Bar value={c.persons} max={top} label={`${cameraName(c.camera_id)}: ${c.persons} people`} />
              <span className="small muted num">{c.persons}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}

export default function ActivityPage() {
  // The page's camera buttons and the top bar's camera filter are one setting, so choosing a
  // camera in either place shows the same thing in both.
  const { cameras, cameraName, cameraFilter: camera, setCameraFilter: setCamera } = useSite();
  const state = useAsync(() => api.activity({ camera_id: camera || undefined, limit: 300 }), [camera]);
  const [open, setOpen] = useState<Set<string>>(new Set());
  const [box, setBox] = useState<{ ref: string; caption: string } | null>(null);

  useLiveTopic<ActivitySummary>("activity", (a) =>
    state.setData((prev) => {
      if (!prev || !a?.camera_id || (camera && a.camera_id !== camera)) return prev;
      return [a, ...prev.filter((x) => key(x) !== key(a))];
    }),
  );

  const grouped = useMemo(() => {
    const list = [...(state.data ?? [])].sort((a, b) => b.window_start - a.window_start);
    const days: { day: string; items: ActivitySummary[] }[] = [];
    for (const a of list) {
      const d = fmtDay(a.window_start);
      const last = days[days.length - 1];
      if (last && last.day === d) last.items.push(a);
      else days.push({ day: d, items: [a] });
    }
    return days;
  }, [state.data]);

  const toggle = (k: string) =>
    setOpen((s) => {
      const n = new Set(s);
      if (n.has(k)) n.delete(k);
      else n.add(k);
      return n;
    });

  return (
    <div className="page">
      <PageHeader title="Activity log" sub="Five-minute summaries per camera. Open a summary to see each person who appeared and the frame where they were first seen." />
      <div className="seg seg-wrap" role="group" aria-label="Filter by camera">
        <button type="button" aria-pressed={camera === ""} onClick={() => setCamera("")}>
          All cameras
        </button>
        {(cameras.data ?? []).map((c) => (
          <button key={c.camera_id} type="button" aria-pressed={camera === c.camera_id} onClick={() => setCamera(c.camera_id)}>
            {c.name}
          </button>
        ))}
      </div>
      <AsyncBlock state={state} empty={<Empty title="No activity has been summarised yet.">A summary is written for each camera every five minutes of footage.</Empty>}>
        {(d) => (
          <div className="activity">
            <Summary data={d} cameraName={cameraName} />
            {grouped.map((g) => (
              <section key={g.day} className="activity-day">
                <h2 className="activity-day-label">{g.day}</h2>
                <ol className="activity-list">
                  {g.items.map((a) => {
                    const k = key(a);
                    const isOpen = open.has(k);
                    return (
                      <li key={k} className={`act${a.events > 0 ? " has-events" : ""}`}>
                        <button type="button" className="act-head" aria-expanded={isOpen} onClick={() => toggle(k)}>
                          <span className="act-time num">
                            {fmtShortTime(a.window_start)}
                            <span className="muted"> to {fmtShortTime(a.window_end)}</span>
                          </span>
                          <span className="act-cam">{cameraName(a.camera_id)}</span>
                          <span className="act-text">{a.text}</span>
                          <span className="act-counts">
                            <span>
                              <span className="num">{a.persons}</span> {a.persons === 1 ? "person" : "people"}
                            </span>
                            {a.events > 0 ? (
                              <span className="act-events">
                                <span className="num">{a.events}</span> {a.events === 1 ? "event" : "events"}
                              </span>
                            ) : null}
                          </span>
                          <span className="disclosure-caret" aria-hidden="true" />
                        </button>
                        {isOpen ? (
                          a.entries.length === 0 ? (
                            <p className="act-empty muted small">No per-person entries were recorded for this window.</p>
                          ) : (
                            <ul className="act-entries">
                              {a.entries.map((e) => (
                                <li key={e.tracklet_id}>
                                  <Thumb
                                    refId={e.frame_ref}
                                    alt={`Frame where ${e.global_id ?? "this person"} was first seen`}
                                    className="thumb-frame"
                                    onClick={e.frame_ref ? () => setBox({ ref: e.frame_ref as string, caption: `${e.global_id ?? "Unidentified"} first seen on ${cameraName(e.camera_id)}, ${fmtDateTime(e.first_seen)}` }) : undefined}
                                  />
                                  <div>
                                    <GidChip gid={e.global_id} />
                                    <span className="small num">First seen {fmtTime(e.first_seen)}</span>
                                    <span className="row-sub mono">{e.tracklet_id}</span>
                                  </div>
                                </li>
                              ))}
                            </ul>
                          )
                        ) : null}
                      </li>
                    );
                  })}
                </ol>
              </section>
            ))}
          </div>
        )}
      </AsyncBlock>
      {box ? <Lightbox refId={box.ref} caption={box.caption} onClose={() => setBox(null)} /> : null}
    </div>
  );
}
