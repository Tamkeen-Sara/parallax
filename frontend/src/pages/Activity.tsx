import { useMemo, useState } from "react";
import { api, type ActivitySummary } from "../api";
import { useSite } from "../cameras";
import { AsyncBlock, Empty, GidChip, Lightbox, PageHeader, Thumb } from "../components/ui";
import { useLiveTopic } from "../useLive";
import { fmtDateTime, fmtDay, fmtShortTime, fmtTime, useAsync } from "../util";

const key = (a: ActivitySummary) => `${a.camera_id}:${a.window_start}`;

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
        {() => (
          <div className="activity">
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
