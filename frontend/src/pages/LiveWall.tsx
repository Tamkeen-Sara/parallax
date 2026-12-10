import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, snapshotUrl, type CameraInfo, type Case, type EventStatus, type LiveMetrics, type ParallaxEvent, type Severity } from "../api";
import { useSite } from "../cameras";
import { useSession } from "../session";
import { CameraFilterNote } from "../components/CameraFilterNote";
import { Empty, ErrorNote, EventStatusBadge, GidChip, Loading, PageHeader, SeverityBadge } from "../components/ui";
import { useLive, useLiveTopic, type AlertMessage, type TracksMessage } from "../useLive";
import { fmtDateTime, fmtShortTime, humanize } from "../util";

interface QueueItem {
  event_id: string;
  kind: string;
  severity: Severity;
  camera_id: string;
  ts: number;
  status: EventStatus | "alert";
  case_id?: string;
  acked_by?: string;
  fresh?: boolean;
}

const QUEUE_LIMIT = 80;

export function isAcked(e: ParallaxEvent): string | undefined {
  const p = e.payload ?? {};
  const by = p.acked_by ?? p.ack_by ?? (p.acked ? "operator" : undefined);
  return typeof by === "string" ? by : undefined;
}

function fromEvent(e: ParallaxEvent): QueueItem {
  return {
    event_id: e.event_id,
    kind: e.kind,
    severity: e.severity,
    camera_id: e.camera_id,
    ts: e.ts_start,
    status: e.status,
    case_id: typeof e.payload?.case_id === "string" ? e.payload.case_id : undefined,
    acked_by: isAcked(e),
  };
}

function upsert(list: QueueItem[], item: Partial<QueueItem> & { event_id: string }, fresh: boolean): QueueItem[] {
  const i = list.findIndex((x) => x.event_id === item.event_id);
  if (i >= 0) {
    const merged = { ...list[i], ...Object.fromEntries(Object.entries(item).filter(([, v]) => v !== undefined)) } as QueueItem;
    const next = list.slice();
    next[i] = merged;
    return next;
  }
  if (!item.kind) return list;
  return [{ ...(item as QueueItem), fresh }, ...list].sort((a, b) => b.ts - a.ts).slice(0, QUEUE_LIMIT);
}

const SEV_RANK: Record<Severity, number> = { critical: 4, high: 3, medium: 2, low: 1, info: 0 };

const isOpen = (i: QueueItem) => !i.acked_by && i.status !== "closed_normal";

export default function LiveWall() {
  const { cameras, showsCamera } = useSite();
  const { tracks: allTracks, latest } = useLive();
  const metrics = latest.metrics?.data as LiveMetrics | undefined;
  const fullQueue = useAlertQueue();

  // The top bar's camera filter narrows every part of the desk: tiles, people, alerts, the
  // summary and the timeline. The queue keeps loading every camera, so clearing the filter
  // shows everything again at once.
  const [place, setPlace] = useState<"all" | "in_session" | "open_areas">("all");
  const [section, setSection] = useState("");
  const sections = useMemo(() => [...new Set((cameras.data ?? []).map((c) => c.session?.section).filter((s): s is string => !!s))].sort(), [cameras.data]);
  const hasTimetable = (cameras.data ?? []).some((c) => c.room);
  const shownCameras = useMemo(
    () =>
      cameras.data
        ? cameras.data.filter(
            (c) =>
              showsCamera(c.camera_id) &&
              (place === "all" || (place === "in_session" ? !!c.session : c.room_kind === "corridor" || c.room_kind === "entrance")) &&
              (!section || c.session?.section === section),
          )
        : undefined,
    [cameras.data, showsCamera, place, section],
  );
  const tracks = useMemo(() => Object.fromEntries(Object.entries(allTracks).filter(([id]) => showsCamera(id))), [allTracks, showsCamera]);
  const queue = useMemo(
    () => ({ ...fullQueue, items: fullQueue.items ? fullQueue.items.filter((i) => showsCamera(i.camera_id)) : null }),
    [fullQueue, showsCamera],
  );

  return (
    <div className="live">
      <div className="live-main">
        <div className="live-head">
          <h1>Live wall</h1>
          <p className="page-sub">Every camera of the site as the pipeline sees it now. Open a camera for its detail, or filter the wall by class; boxes and identity tags are drawn by the server on each stream.</p>
        </div>
        <CameraFilterNote />
        {hasTimetable && (
          <div className="wall-filter" role="group" aria-label="Filter the wall by timetable">
            <label>
              Show
              <select value={place} onChange={(e) => setPlace(e.target.value as typeof place)}>
                <option value="all">All cameras</option>
                <option value="in_session">Rooms with a class now</option>
                <option value="open_areas">Corridors and entrances</option>
              </select>
            </label>
            <label>
              Section
              <select value={section} onChange={(e) => setSection(e.target.value)} disabled={!sections.length}>
                <option value="">Any section</option>
                {sections.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
          </div>
        )}
        <DeskSummary items={queue.items} cameras={shownCameras ?? []} tracks={tracks} />
        {shownCameras === undefined ? (
          cameras.error ? (
            <ErrorNote message={cameras.error} onRetry={cameras.reload} />
          ) : (
            <Loading label="Loading cameras" />
          )
        ) : shownCameras.length === 0 ? (
          <Empty title="No cameras are configured for this site.">Add cameras to the site configuration in configs/sites, then restart the backend.</Empty>
        ) : (
          <div className={`wall wall-${Math.min(shownCameras.length, 4)}`}>
            {shownCameras.map((c) => (
              <CameraTile key={c.camera_id} cam={c} live={tracks[c.camera_id]} fps={metrics?.fps?.[c.camera_id]} />
            ))}
          </div>
        )}
        <div className="live-lower">
          <AttentionPanel queue={queue} />
          <AlertTimeline items={queue.items} />
        </div>
        <InViewStrip cameras={shownCameras ?? []} tracks={tracks} />
      </div>
      <AlertQueue queue={queue} />
    </div>
  );
}

// The desk at a glance: open alerts by severity, what is still unacknowledged, and whether the
// cameras and the footage are running. Everything comes from data the page already holds.
function DeskSummary({ items, cameras, tracks }: { items: QueueItem[] | null; cameras: CameraInfo[]; tracks: Record<string, TracksMessage> }) {
  const { health } = useSite();
  const open = (items ?? []).filter(isOpen);
  const count = (s: Severity) => open.filter((i) => i.severity === s).length;
  const running = cameras.filter((c) => c.running).length;
  const people = Object.values(tracks).reduce((n, t) => n + (t?.tracks.length ?? 0), 0);
  const h = health.data;
  const footage = !h ? "Not reporting" : h.running ? "Live" : h.finished ? "Finished" : "Paused";
  const stats: { label: string; value: string | number; dot: string; hot?: boolean }[] = [
    { label: "Critical open", value: items ? count("critical") : "...", dot: "critical", hot: count("critical") > 0 },
    { label: "High open", value: items ? count("high") : "...", dot: "high" },
    { label: "Medium open", value: items ? count("medium") : "...", dot: "medium" },
    { label: "Unacknowledged", value: items ? open.length : "...", dot: open.length ? "medium" : "ok" },
    { label: "Cameras running", value: `${running} of ${cameras.length}`, dot: running ? "ok" : "off" },
    { label: "People in view", value: people, dot: people ? "ok" : "off" },
    { label: "Footage", value: footage, dot: h?.running ? "ok" : "off" },
  ];
  return (
    <section className="desk-summary" aria-label="Desk summary">
      {stats.map((s, i) => (
        <div key={s.label} className={`desk-stat${s.hot ? " hot" : ""}`} style={{ animationDelay: `${i * 50}ms` }}>
          <span className="desk-stat-value">
            <span className={`desk-dot ${s.dot}`} aria-hidden="true" />
            <span className="num">{s.value}</span>
          </span>
          <span className="desk-stat-label">{s.label}</span>
        </div>
      ))}
    </section>
  );
}

// The most urgent open alerts, larger than in the queue, with their actions at hand. When none
// are open it says so plainly.
function AttentionPanel({ queue }: { queue: AlertQueueState }) {
  const { cameraName } = useSite();
  const { canAct } = useSession();
  const top = (queue.items ?? [])
    .filter(isOpen)
    .sort((a, b) => SEV_RANK[b.severity] - SEV_RANK[a.severity] || b.ts - a.ts)
    .slice(0, 3);
  return (
    <section className="attention" aria-label="Needs your attention">
      <div className="attention-head">
        <h2>Needs your attention</h2>
        <span className="muted small">Most severe first</span>
      </div>
      {queue.items === null ? (
        <Loading label="Loading events" />
      ) : top.length === 0 ? (
        <div className="all-clear">
          <span className="all-clear-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24">
              <path d="M5 12l5 5L19 7" />
            </svg>
          </span>
          <div>
            <strong>All clear</strong>
            <p className="muted small">No open alerts. New ones appear here and in the queue as soon as the server raises them.</p>
          </div>
        </div>
      ) : (
        <div className="attention-list">
          {top.map((i, n) => (
            <article key={i.event_id} className={`attn sev-line-${i.severity}`} style={{ animationDelay: `${n * 70}ms` }}>
              <div className="attn-title">
                {humanize(i.kind)}
                <SeverityBadge severity={i.severity} />
              </div>
              <div className="attn-meta">
                <span>{cameraName(i.camera_id)}</span>
                <span className="num">{fmtDateTime(i.ts)}</span>
                {i.status === "alert" ? null : <EventStatusBadge status={i.status} />}
                {i.case_id ? <span>Case {i.case_id}</span> : null}
              </div>
              <div className="attn-actions">
                <button type="button" className="btn btn-small" onClick={() => queue.open(i)}>
                  {i.case_id ? "Open case" : "Open event"}
                </button>
                {canAct ? (
                  <button type="button" className="btn btn-small btn-primary" disabled={queue.busy.has(i.event_id)} onClick={() => void queue.ack(i.event_id)}>
                    {queue.busy.has(i.event_id) ? "Acknowledging" : "Acknowledge"}
                  </button>
                ) : null}
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

// Alerts in the hour up to the newest one, in five minute buckets. Each bar takes the colour of
// the most severe alert inside it, so a burst of serious alerts stands out at a glance.
function AlertTimeline({ items }: { items: QueueItem[] | null }) {
  const { health } = useSite();
  const list = items ?? [];
  const newest = Math.max(health.data?.sim_time ?? 0, ...list.map((i) => i.ts), 0);
  const BUCKET = 300;
  const buckets = Array.from({ length: 12 }, (_, b) => {
    const end = newest - (11 - b) * BUCKET;
    const inside = list.filter((i) => i.ts > end - BUCKET && i.ts <= end);
    const worst = inside.reduce<Severity | null>((w, i) => (!w || SEV_RANK[i.severity] > SEV_RANK[w] ? i.severity : w), null);
    return { n: inside.length, worst, end };
  });
  const max = Math.max(1, ...buckets.map((b) => b.n));
  const total = buckets.reduce((n, b) => n + b.n, 0);
  const clock = fmtShortTime;
  return (
    <section className="timeline" aria-label="Alerts in the last hour">
      <div className="timeline-head">
        <h2>Last hour</h2>
        <span className="muted small">
          <span className="num">{total}</span> alerts
        </span>
      </div>
      {newest === 0 ? (
        <p className="muted small">The timeline fills in once the first alert arrives.</p>
      ) : (
        <>
          <div className="timeline-bars" role="img" aria-label={`${total} alerts in the hour up to ${clock(newest)}`}>
            {buckets.map((b, i) => (
              <span
                key={i}
                className={`timeline-bar ${b.worst ?? ""}`}
                style={{ height: `${b.n ? Math.max(8, (b.n / max) * 100) : 3}%`, animationDelay: `${i * 35}ms` }}
                title={`${b.n} alerts by ${clock(b.end)}`}
              />
            ))}
          </div>
          <div className="timeline-axis">
            <span>{clock(newest - 3600)}</span>
            <span>{clock(newest)}</span>
          </div>
          <div className="timeline-key">
            <span>
              <span className="desk-dot critical" aria-hidden="true" />
              Critical or high
            </span>
            <span>
              <span className="desk-dot medium" aria-hidden="true" />
              Medium
            </span>
          </div>
        </>
      )}
    </section>
  );
}

function CameraTile({ cam, live, fps }: { cam: CameraInfo; live?: TracksMessage; fps?: number }) {
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const people = live?.tracks.length ?? 0;
  const shownFps = typeof fps === "number" ? fps : cam.fps;
  // The tile always shows the frame the server processed, and the time printed under it is the
  // server's footage time for that frame. A reload or a second browser shows the same moment.
  const frameTs = live?.ts ?? cam.frame_ts ?? null;
  // A stored evidence clip plays only when asked for, and is labelled as stored, never as live.
  const [clip, setClip] = useState<string | null>(null);
  const [clipOpen, setClipOpen] = useState(false);
  useEffect(() => {
    setClipOpen(false);
    if (cam.running) {
      setClip(null);
      return;
    }
    api
      .playback(cam.camera_id)
      .then((r) => setClip(r?.url ?? null))
      .catch(() => setClip(null));
  }, [cam.camera_id, cam.running]);

  // Retry a dropped stream every few seconds.
  useEffect(() => {
    if (!failed) return;
    const id = window.setTimeout(() => {
      setFailed(false);
      setAttempt((a) => a + 1);
    }, 5000);
    return () => window.clearTimeout(id);
  }, [failed]);

  return (
    <figure className="tile">
      <div className="tile-frame">
        {clip && clipOpen ? (
          <video className="tile-clip" src={clip} autoPlay muted playsInline preload="auto" controls aria-label={`Stored evidence clip of ${cam.name}, not live`} />
        ) : failed ? (
          <div className="tile-nosignal">
            <span>No signal</span>
            <span className="muted small">Retrying the stream</span>
          </div>
        ) : (
          <SnapshotImage key={attempt} cameraId={cam.camera_id} alt={`${cam.running ? "Live view" : "Last processed frame"} of ${cam.name}`} onError={() => setFailed(true)} />
        )}
        <span className={`fps ${cam.running ? "" : "stopped"}`} title="Frames processed per second">
          {clip && clipOpen ? "Stored clip" : cam.running ? `${shownFps ? shownFps.toFixed(1) : "0.0"} fps` : "Stopped"}
        </span>
      </div>
      <figcaption>
        <Link className="tile-name" to={`/monitor/cameras/${encodeURIComponent(cam.camera_id)}`} title="Open this camera's page">
          {cam.name}
        </Link>
        <span className="tile-loc">{cam.room ? `${cam.room}${cam.room_kind === "classroom" ? "" : ` (${cam.room_kind})`}` : cam.location || cam.camera_id}</span>
        <span className="tile-time num" title="Footage time of the frame shown, from the server">
          {frameTs ? `Frame ${fmtDateTime(frameTs)}` : "No frame yet"}
        </span>
        {cam.room && (
          <span className={`tile-session ${cam.session ? "on" : ""}`} title={cam.session ? `${cam.session.course_title || cam.session.course_code}, ${cam.session.start} to ${cam.session.end}` : "Nothing is timetabled here now"}>
            {cam.session ? `${cam.session.label} ${cam.session.start} to ${cam.session.end}` : "No class now"}
          </span>
        )}
        <span className="tile-count" title="People tracked in the latest frame">
          {people} in view
        </span>
        {clip && !cam.running && (
          <button type="button" className="tile-clip-toggle" onClick={() => setClipOpen((o) => !o)}>
            {clipOpen ? "Back to the last processed frame" : "Play the stored evidence clip"}
          </button>
        )}
      </figcaption>
    </figure>
  );
}

// Each tile asks for the camera's latest frame as a short request and asks again once it has
// loaded. An MJPEG stream per tile held one of the six connections a browser allows per host, so
// with five cameras one tile (or the rest of the app) waited for a free connection and stayed
// black. A camera between recordings keeps its last frame, so a missing frame is not an error
// until it has been missing for a while.
const FRAME_INTERVAL_MS = 125;
const MISSES_BEFORE_NO_SIGNAL = 40;

function SnapshotImage({ cameraId, alt, onError }: { cameraId: string; alt: string; onError: () => void }) {
  const [n, setN] = useState(0);
  const [seen, setSeen] = useState(false);
  const misses = useRef(0);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const next = (delay: number) => {
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setN((x) => x + 1), delay);
  };
  // Until the camera's first recording starts there is no frame; say so instead of showing a
  // broken image. Once a frame has been seen, the last one stays up between recordings.
  return (
    <>
      {seen ? null : (
        <div className="tile-nosignal">
          <span>Waiting for footage</span>
          <span className="muted small">This camera's first recording has not started yet</span>
        </div>
      )}
      <img
        src={`${snapshotUrl(cameraId)}?n=${n}`}
        alt={alt}
        hidden={!seen}
        onLoad={() => {
          misses.current = 0;
          setSeen(true);
          next(FRAME_INTERVAL_MS);
        }}
        onError={() => {
          misses.current += 1;
          if (seen && misses.current >= MISSES_BEFORE_NO_SIGNAL) onError();
          else next(1000);
        }}
      />
    </>
  );
}

function InViewStrip({ cameras, tracks }: { cameras: CameraInfo[]; tracks: Record<string, TracksMessage> }) {
  const ids = cameras.length ? cameras.map((c) => c.camera_id) : Object.keys(tracks);
  const name = (id: string) => cameras.find((c) => c.camera_id === id)?.name ?? id;
  const total = ids.reduce((n, id) => n + (tracks[id]?.tracks.length ?? 0), 0);
  return (
    <section className="inview" aria-label="People in view now">
      <div className="inview-head">
        <h2>People in view now</h2>
        <span className="muted small">
          {total} tracked across {ids.length} {ids.length === 1 ? "camera" : "cameras"}. A question mark means the match is tentative.
        </span>
      </div>
      {ids.length === 0 ? (
        <p className="muted small">Nobody is being tracked yet.</p>
      ) : (
        <div className="inview-rows">
          {ids.map((id) => {
            const t = tracks[id]?.tracks ?? [];
            const named = t.filter((x) => x.global_id);
            const unassigned = t.length - named.length;
            return (
              <div key={id} className="inview-row">
                <span className="inview-cam">{name(id)}</span>
                <div className="chips">
                  {named.map((x) => (
                    <GidChip key={x.local_track_id} gid={x.global_id} verdict={x.verdict} tentative={x.tentative} />
                  ))}
                  {unassigned > 0 ? <span className="chip-plain">{unassigned} not yet identified</span> : null}
                  {t.length === 0 ? <span className="muted small">Nobody in view</span> : null}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}

interface AlertQueueState {
  items: QueueItem[] | null;
  error: string | null;
  ackErr: string | null;
  busy: Set<string>;
  load: () => void;
  ack: (id: string) => Promise<void>;
  open: (i: QueueItem) => void;
}

// The alert list, loaded once and kept current from the live feed. The queue, the attention
// panel and the desk summary all read this one state, so they always agree.
function useAlertQueue(): AlertQueueState {
  const navigate = useNavigate();
  const [items, setItems] = useState<QueueItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<Set<string>>(new Set());
  const [ackErr, setAckErr] = useState<string | null>(null);

  const load = () => {
    api
      .events({ limit: 60 })
      .then((evs) => {
        setItems((prev) => {
          let list = evs.map(fromEvent).sort((a, b) => b.ts - a.ts);
          // Keep any live items that arrived before the list loaded.
          for (const p of prev ?? []) list = upsert(list, p, !!p.fresh);
          return list;
        });
        setError(null);
      })
      .catch((e: unknown) => {
        setError(e instanceof Error ? e.message : String(e));
        setItems((prev) => prev ?? []);
      });
  };
  useEffect(load, []);

  useLiveTopic<AlertMessage>("alert", (a) =>
    setItems((prev) => upsert(prev ?? [], { event_id: a.event_id, kind: a.kind, severity: a.severity, camera_id: a.camera_id, ts: a.ts, status: "confirmed" }, true)),
  );
  useLiveTopic<ParallaxEvent>("event", (e) => setItems((prev) => upsert(prev ?? [], fromEvent(e), true)));
  useLiveTopic<ParallaxEvent>("event_update", (e) => setItems((prev) => upsert(prev ?? [], fromEvent(e), false)));
  useLiveTopic<Case>("case", (c) => {
    if (!c?.event_id) return;
    setItems((prev) => upsert(prev ?? [], { event_id: c.event_id as string, case_id: c.case_id }, false));
  });

  const ack = async (id: string) => {
    setBusy((b) => new Set(b).add(id));
    setAckErr(null);
    try {
      const e = await api.ack(id);
      setItems((prev) => upsert(prev ?? [], { ...fromEvent(e), acked_by: isAcked(e) ?? "operator", fresh: false }, false));
    } catch (err) {
      setAckErr(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy((b) => {
        const n = new Set(b);
        n.delete(id);
        return n;
      });
    }
  };

  const open = (i: QueueItem) => navigate(i.case_id ? `/investigate/cases/${encodeURIComponent(i.case_id)}` : `/investigate/events/${encodeURIComponent(i.event_id)}`);

  return { items, error, ackErr, busy, load, ack, open };
}

// How many queue rows show before "Show more"; each press adds the same again.
const QUEUE_PAGE = 20;

function AlertQueue({ queue }: { queue: AlertQueueState }) {
  const { cameraName } = useSite();
  const { canAct } = useSession();
  const { items, error, ackErr, busy, load, ack, open } = queue;
  const [filter, setFilter] = useState<"open" | "all">("open");
  const [limit, setLimit] = useState(QUEUE_PAGE);

  // Open alerts come first. Under "All", handled ones (acknowledged or closed as normal) follow
  // in their own group, so nothing that still needs a person is buried under finished work.
  const { shown, handledFrom } = useMemo(() => {
    const list = items ?? [];
    const openItems = list.filter(isOpen);
    if (filter === "open") return { shown: openItems, handledFrom: -1 };
    const handled = list.filter((i) => !isOpen(i));
    return { shown: [...openItems, ...handled], handledFrom: handled.length ? openItems.length : -1 };
  }, [items, filter]);
  const openCount = (items ?? []).filter(isOpen).length;
  const visible = shown.slice(0, limit);

  return (
    <aside className="queue" aria-label="Alert queue">
      <div className="queue-head">
        <h2>
          Alerts <span className={`queue-count num${openCount === 0 ? " zero" : ""}`}>{openCount}</span>
        </h2>
        <div className="seg" role="group" aria-label="Filter alerts">
          <button type="button" aria-pressed={filter === "open"} onClick={() => setFilter("open")}>
            Needs attention
          </button>
          <button type="button" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>
            All
          </button>
        </div>
      </div>
      {error ? <ErrorNote message={error} onRetry={load} /> : null}
      {ackErr ? <p className="form-error">{ackErr}</p> : null}
      {items === null ? (
        <Loading label="Loading events" />
      ) : shown.length === 0 && error ? null : shown.length === 0 ? (
        <Empty title={filter === "open" ? "Nothing needs attention." : "No events yet."}>New alerts appear here as soon as the server raises them.</Empty>
      ) : (
        <ol className="queue-list">
          {visible.map((i, n) => (
            <Fragment key={i.event_id}>
            {n === handledFrom ? <li className="queue-group">Handled</li> : null}
            <li className={`qi sevline-${i.severity}${i.fresh ? " fresh" : ""}${i.acked_by ? " acked" : ""}`}>
              <button type="button" className="qi-body" onClick={() => open(i)}>
                <span className="qi-top">
                  <span className="qi-kind">{humanize(i.kind)}</span>
                  <SeverityBadge severity={i.severity} />
                </span>
                <span className="qi-meta">
                  <span>{cameraName(i.camera_id)}</span>
                  <span className="num">{fmtDateTime(i.ts)}</span>
                </span>
                <span className="qi-status">
                  {i.status === "alert" ? null : <EventStatusBadge status={i.status} />}
                  {i.case_id ? <span className="muted small">Case {i.case_id}</span> : null}
                </span>
              </button>
              <div className="qi-actions">
                {i.acked_by ? (
                  <span className="acked-by">Acknowledged by {i.acked_by}</span>
                ) : !canAct ? null : (
                  <button type="button" className="btn btn-small" disabled={busy.has(i.event_id)} onClick={() => ack(i.event_id)}>
                    {busy.has(i.event_id) ? "Acknowledging" : "Acknowledge"}
                  </button>
                )}
              </div>
            </li>
            </Fragment>
          ))}
        </ol>
      )}
      {shown.length > limit ? (
        <button type="button" className="btn btn-quiet queue-more" onClick={() => setLimit((l) => l + QUEUE_PAGE)}>
          Show more ({shown.length - limit} left)
        </button>
      ) : null}
    </aside>
  );
}

// The alert centre of the Monitor area: the same queue as beside the live wall, on its own screen,
// so a guard on a phone opens it directly.
export function AlertsPage() {
  const queue = useAlertQueue();
  return (
    <div className="page alerts-page">
      <PageHeader title="Alerts" sub="Alerts that need a decision come first. Acknowledge one, or open it to see its evidence and case." />
      <AlertQueue queue={queue} />
    </div>
  );
}
