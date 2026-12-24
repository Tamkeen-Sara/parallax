import { Fragment, useEffect, useRef, useState, type MouseEvent as ReactMouseEvent, type RefObject } from "react";
import { Link, useParams } from "react-router-dom";
import { api, rawSnapshotUrl, sessionToken, withSite, type ParallaxEvent, type PersonLook } from "../api";
import { useSite } from "../cameras";
import { Empty, ErrorNote, EventStatusBadge, KeyValue, Loading, PageHeader, SeverityBadge } from "../components/ui";
import { useLive, type LiveTrack } from "../useLive";
import { fmtDateTime, fmtPct, fmtTime, humanize, useAsync } from "../util";

// Monitor, one camera (/monitor/cameras/:id): its live feed, the events it raised on a timeline,
// and its health from the live pipeline. Reached from a tile on the live wall or from the 3D view.

const TIMELINE_W = 720;
const TIMELINE_H = 56;

/** Events of one camera placed along the footage time they cover, coloured by severity. */
function Timeline({ events }: { events: ParallaxEvent[] }) {
  const ts = events.map((e) => e.ts_start);
  const t0 = Math.min(...ts);
  const t1 = Math.max(...ts);
  const span = Math.max(1, t1 - t0);
  const x = (t: number) => 12 + ((t - t0) / span) * (TIMELINE_W - 24);
  return (
    <figure className="cam-timeline">
      <svg viewBox={`0 0 ${TIMELINE_W} ${TIMELINE_H}`} role="img" aria-label={`${events.length} events from ${fmtDateTime(t0)} to ${fmtDateTime(t1)}`}>
        <line x1={12} x2={TIMELINE_W - 12} y1={TIMELINE_H / 2} y2={TIMELINE_H / 2} className="cam-timeline-axis" />
        {events.map((e) => (
          <Link key={e.event_id} to={`/investigate/events/${encodeURIComponent(e.event_id)}`}>
            <circle cx={x(e.ts_start)} cy={TIMELINE_H / 2} r={6} className={`cam-timeline-dot sev-${e.severity ?? "info"}`}>
              <title>{`${humanize(e.kind)}, ${fmtDateTime(e.ts_start)}`}</title>
            </circle>
          </Link>
        ))}
      </svg>
      <figcaption className="muted small">
        <span className="num">{fmtDateTime(t0)}</span> to <span className="num">{fmtDateTime(t1)}</span>, footage time. Each dot opens its event.
      </figcaption>
    </figure>
  );
}

interface RawFrame {
  url: string;
  width: number;
  height: number;
}

// Polls the camera's own, larger, unannotated frame (no box or label baked in, unlike the wall's
// small tiles) and keeps its native pixel size, in X-Frame-Width/Height, so the box overlay drawn
// from live track data lines up with it exactly, however the frame itself is or isn't resized.
function useRawFrame(cameraId: string): RawFrame | null {
  const [frame, setFrame] = useState<RawFrame | null>(null);
  const urlRef = useRef<string | null>(null);
  useEffect(() => {
    let stopped = false;
    let timer: number | undefined;
    const token = sessionToken();
    const tick = async () => {
      try {
        const res = await fetch(withSite(rawSnapshotUrl(cameraId)), { headers: token ? { Authorization: `Bearer ${token}` } : {} });
        if (res.ok) {
          const width = Number(res.headers.get("X-Frame-Width") || 0);
          const height = Number(res.headers.get("X-Frame-Height") || 0);
          const blob = await res.blob();
          if (!stopped && width && height) {
            const url = URL.createObjectURL(blob);
            setFrame({ url, width, height });
            if (urlRef.current) URL.revokeObjectURL(urlRef.current);
            urlRef.current = url;
          }
        }
      } catch {
        // A dropped request just retries below; the last frame stays on screen.
      }
      if (!stopped) timer = window.setTimeout(tick, 350);
    };
    void tick();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    };
  }, [cameraId]);
  return frame;
}

interface HoverState {
  track: LiveTrack;
  x: number;
  y: number;
}

type LookState = { status: "loading" } | { status: "ready"; look: PersonLook } | { status: "none" };

// The ground truth sheet's fields, in its order, with the words an annotator would read.
const LOOK_FIELDS: [string, string][] = [
  ["upper_type", "Upper"],
  ["upper_colour", "Upper colour"],
  ["lower_type", "Lower"],
  ["lower_colour", "Lower colour"],
  ["outer_layer", "Outer layer"],
  ["head_covering", "Head"],
  ["face_covering", "Face covering"],
];

// What hovering a box shows: the id (or "not yet identified"), the verdict, and the person in the
// ground truth's own words: attire, carried items, and the latest posture and activity the
// behaviour labeller recorded. Model internals (crop quality, match scores) stay on the Identity page.
function PersonTooltip({ hover }: { hover: HoverState }) {
  const [state, setState] = useState<LookState>({ status: "none" });
  const gid = hover.track.global_id;
  useEffect(() => {
    if (!gid) {
      setState({ status: "none" });
      return;
    }
    setState({ status: "loading" });
    let cancelled = false;
    api
      .personLook(gid)
      .then((look) => {
        if (!cancelled) setState({ status: "ready", look });
      })
      .catch(() => {
        if (!cancelled) setState({ status: "none" });
      });
    return () => {
      cancelled = true;
    };
  }, [gid]);

  const look = state.status === "ready" ? state.look : undefined;
  const fields = look ? LOOK_FIELDS.filter(([k]) => look.attire[k] && look.attire[k].value !== "none") : [];
  const b = look?.behaviour;
  const doing = b ? (b.role === "teacher" ? b.teacher_activity : b.activity) : null;

  return (
    <div className="cam-tooltip" style={{ left: hover.x, top: hover.y }} role="status">
      <strong>{gid ?? "Not yet identified"}</strong>
      {hover.track.verdict ? <span className="muted small"> · {humanize(hover.track.verdict)}</span> : null}
      {state.status === "loading" ? <p className="muted small">Loading</p> : null}
      {b ? (
        <p className="small">
          {humanize(b.role)}, {humanize(b.posture)}
          {doing && doing !== "none" ? `, ${humanize(doing)}` : ""}
          <span className="muted"> at {fmtTime(b.ts)}</span>
        </p>
      ) : null}
      {look?.phone_share_last_hour != null ? (
        <p className="small muted">Phone in use in {fmtPct(look.phone_share_last_hour)} of the last hour's samples</p>
      ) : null}
      {fields.length ? (
        <dl className="look-fields small">
          {fields.map(([k, label]) => (
            <Fragment key={k}>
              <dt>{label}</dt>
              <dd title={`From the ${look!.attire[k].source}`}>{humanize(look!.attire[k].value)}</dd>
            </Fragment>
          ))}
          {look!.carried.length ? (
            <>
              <dt>Carrying</dt>
              <dd>{look!.carried.map(humanize).join(", ")}</dd>
            </>
          ) : null}
        </dl>
      ) : look ? (
        <p className="muted small">No attire recorded yet.</p>
      ) : null}
      {look && !b ? <p className="muted small">No posture or activity labelled yet.</p> : null}
    </div>
  );
}

// A stable pick from the fixed eight-colour track palette (theme/themes.css), the way the ground
// truth clips give every annotated track its own hue: a thin box in that colour reads as one
// continuous person across frames, the way a single flat accent colour for everyone known does
// not. The index comes from the id, never a colour value, so the palette stays theme owned.
function idTrackIndex(id: string): number {
  let h = 0;
  for (let i = 0; i < id.length; i++) h = (h * 31 + id.charCodeAt(i)) >>> 0;
  return h % 8;
}

// Boxes and ids drawn from the live tracks feed, not baked into the image: text stays crisp at
// any size, and each box takes the pointer so hovering it can show who the pipeline thinks it is.
function CameraOverlay({ frame, tracks, onHover }: { frame: RawFrame; tracks: LiveTrack[]; onHover: (h: HoverState | null) => void }) {
  const move = (t: LiveTrack) => (e: ReactMouseEvent<SVGGElement>) => {
    const box = e.currentTarget.closest(".cam-feed-frame")?.getBoundingClientRect();
    if (!box) return;
    onHover({ track: t, x: e.clientX - box.left + 16, y: e.clientY - box.top + 16 });
  };
  return (
    <svg className="cam-overlay" viewBox={`0 0 ${frame.width} ${frame.height}`} preserveAspectRatio="xMidYMid meet" aria-hidden="true">
      {tracks.map((t) => {
        const [x0, y0, x1, y1] = t.bbox;
        const known = !!t.global_id && !t.tentative;
        const idx = idTrackIndex(t.global_id ?? `local-${t.local_track_id}`);
        return (
          <g
            key={t.local_track_id}
            className={`cam-overlay-box id-track-${idx} ${known ? "known" : "tentative"}`}
            onMouseMove={move(t)}
            onMouseLeave={() => onHover(null)}
          >
            <rect x={x0} y={y0} width={Math.max(0, x1 - x0)} height={Math.max(0, y1 - y0)} />
            <text x={x0} y={Math.max(28, y0 - 8)}>
              {t.global_id ?? t.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function FullscreenButton({ targetRef }: { targetRef: RefObject<HTMLElement | null> }) {
  const [full, setFull] = useState(false);
  useEffect(() => {
    const onChange = () => setFull(document.fullscreenElement === targetRef.current);
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, [targetRef]);
  if (typeof document.fullscreenEnabled !== "undefined" && !document.fullscreenEnabled) return null;
  return (
    <button
      type="button"
      className="cam-fullscreen-btn"
      onClick={() => {
        if (document.fullscreenElement) void document.exitFullscreen();
        else void targetRef.current?.requestFullscreen();
      }}
    >
      {full ? "Exit full screen" : "Full screen"}
    </button>
  );
}

// The feed itself: the camera's own larger frame, boxes and ids drawn on top from live data
// instead of baked in at the wall tile's small size, a hover tooltip of attributes, and a true
// full screen toggle so a dense room's boxes stay readable at any size.
function CameraFeed({ cameraId }: { cameraId: string }) {
  const frame = useRawFrame(cameraId);
  const { tracks } = useLive();
  const live = tracks[cameraId]?.tracks ?? [];
  const [hover, setHover] = useState<HoverState | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  return (
    <div className="cam-feed-frame" ref={containerRef}>
      {frame ? (
        <img src={frame.url} alt={`Live feed of camera ${cameraId}, no box or label drawn in; those are the layer on top`} className="cam-feed-img" />
      ) : (
        <div className="tile-nosignal">
          <span>Waiting for footage</span>
        </div>
      )}
      {frame ? <CameraOverlay frame={frame} tracks={live} onHover={setHover} /> : null}
      {hover ? <PersonTooltip hover={hover} /> : null}
      <FullscreenButton targetRef={containerRef} />
    </div>
  );
}

export default function CameraPage() {
  const { id = "" } = useParams();
  const { cameraName, cameraLocation } = useSite();
  const cams = useAsync(() => api.cameras(), [], 5000);
  const metrics = useAsync(() => api.metrics(), [], 5000);
  const events = useAsync(() => api.events({ camera_id: id, limit: 200 }), [id], 15000);
  const cam = cams.data?.find((c) => c.camera_id === id);
  const latency = metrics.data?.latency_ms?.[id];
  const list = [...(events.data ?? [])].sort((a, b) => b.ts_start - a.ts_start);

  if (cams.data && !cam) {
    return (
      <div className="page">
        <PageHeader title={`Camera ${id}`} sub={<Link to="/monitor/live">Back to the live wall</Link>} />
        <Empty title="This site has no camera with that id">Pick a camera from the live wall or the site in 3D.</Empty>
      </div>
    );
  }

  return (
    <div className="page">
      <PageHeader
        title={cameraName(id) || `Camera ${id}`}
        sub={
          <>
            One camera: its live feed, the events it raised and how the pipeline is keeping up with it.{" "}
            <Link to="/monitor/live">Live wall</Link>
          </>
        }
      />
      <div className="cam-grid">
        <section className="panel cam-feed" aria-label={`Live feed of camera ${id}`}>
          <CameraFeed cameraId={id} />
          <p className="muted small">
            <span className="mono">{id}</span>
            {cameraLocation(id) ? `, ${cameraLocation(id)}` : ""}
          </p>
        </section>
        <section className="panel" aria-labelledby="cam-health">
          <h2 id="cam-health">Health</h2>
          {cams.error ? <ErrorNote message={cams.error} onRetry={cams.reload} /> : null}
          {!cam && !cams.error ? <Loading label="Loading the camera" /> : null}
          {cam ? (
            <KeyValue
              items={[
                ["Pipeline", cam.running ? "Running" : "Stopped"],
                ["Mode", cam.mode === "realtime" ? "Live" : "Replay of recorded footage"],
                ["Frame rate", <span className="num">{cam.fps.toFixed(1)} frames a second</span>],
                ["Frames processed", <span className="num">{cam.frames.toLocaleString()}</span>],
                ["Newest frame", cam.frame_ts ? <span className="num">{fmtDateTime(cam.frame_ts)}</span> : "No frame yet: this camera's first recording starts later in the replay"],
                ["Processing time", latency !== undefined ? <span className="num">{Math.round(latency)} ms a frame</span> : metrics.error ? "Not available" : "Measured once the camera has processed its first frame"],
              ]}
            />
          ) : null}
        </section>
      </div>
      <section className="panel" aria-labelledby="cam-events">
        <h2 id="cam-events">Events from this camera</h2>
        {events.error ? <ErrorNote message={events.error} onRetry={events.reload} /> : null}
        {events.loading && !events.data ? <Loading label="Loading events" /> : null}
        {events.data && list.length === 0 ? <Empty title="No events from this camera yet">Each anomaly the pipeline raises here appears on the timeline and in this list.</Empty> : null}
        {list.length ? (
          <>
            <Timeline events={list} />
            <ol className="cam-events">
              {list.slice(0, 50).map((e) => (
                <li key={e.event_id}>
                  <Link to={`/investigate/events/${encodeURIComponent(e.event_id)}`}>
                    <strong>{humanize(e.kind)}</strong>
                  </Link>{" "}
                  <SeverityBadge severity={e.severity} /> <EventStatusBadge status={e.status} />{" "}
                  <span className="muted small num">{fmtDateTime(e.ts_start)}</span>
                </li>
              ))}
            </ol>
            {list.length > 50 ? <p className="muted small">The 50 newest of {list.length} are listed; the timeline shows them all.</p> : null}
          </>
        ) : null}
      </section>
    </div>
  );
}
