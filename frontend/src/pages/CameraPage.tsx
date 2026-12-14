import { Link, useParams } from "react-router-dom";
import { api, streamUrl, type ParallaxEvent } from "../api";
import { useSite } from "../cameras";
import { Empty, ErrorNote, EventStatusBadge, KeyValue, Loading, PageHeader, SeverityBadge } from "../components/ui";
import { fmtDateTime, humanize, useAsync } from "../util";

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
            <Link to="/monitor/live">Live wall</Link> <span aria-hidden="true">|</span> <Link to={`/monitor/site?camera=${encodeURIComponent(id)}`}>Show on the site in 3D</Link>
          </>
        }
      />
      <div className="cam-grid">
        <section className="panel cam-feed" aria-label={`Live feed of camera ${id}`}>
          <img src={streamUrl(id)} alt={`Live feed of camera ${id}`} className="cam-feed-img" />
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
