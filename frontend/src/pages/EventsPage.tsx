import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, type EventStatus } from "../api";
import { useSite } from "../cameras";
import { Empty, ErrorNote, EventStatusBadge, Loading, PageHeader, SeverityBadge } from "../components/ui";
import { fmtDateTime, humanize, toTs, useAsync } from "../util";

// Investigate, events (/investigate/events): every event the pipeline raised on this site, newest
// first, filtered by kind, status, camera and footage time. Status and camera are filtered by the
// server; kind and time are filtered here, over the newest LIMIT events the server returns.

const LIMIT = 1000;
const STATUSES: EventStatus[] = ["flagged", "confirmed", "escalated", "resolved", "closed_normal", "insufficient", "unknown_kind"];

export default function EventsPage() {
  const { cameras, cameraName, cameraFilter } = useSite();
  const [status, setStatus] = useState("");
  // Follows the header's shared camera filter, so a choice made there carries over here too.
  const [camera, setCamera] = useState(cameraFilter);
  useEffect(() => setCamera(cameraFilter), [cameraFilter]);
  const [kind, setKind] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const state = useAsync(() => api.events({ status: status || undefined, camera_id: camera || undefined, limit: LIMIT }), [status, camera], 15000);
  const all = state.data ?? [];
  const kinds = useMemo(() => [...new Set(all.map((e) => e.kind))].sort(), [all]);
  const lo = toTs(from);
  const hi = toTs(to);
  const shown = all
    .filter((e) => (!kind || e.kind === kind) && (lo === undefined || e.ts_end >= lo) && (hi === undefined || e.ts_start <= hi))
    .sort((a, b) => b.ts_start - a.ts_start);
  const filtered = Boolean(status || camera || kind || from || to);

  return (
    <div className="page">
      <PageHeader title="Events" sub="Every event the pipeline raised on this site. Filter them, then open one to see its evidence and decide on it." />
      <form className="panel search-form events-filters" onSubmit={(e) => e.preventDefault()} aria-label="Filter the events">
        <label className="field">
          <span>Kind</span>
          <select value={kind} onChange={(e) => setKind(e.target.value)}>
            <option value="">Every kind</option>
            {kinds.map((k) => (
              <option key={k} value={k}>
                {humanize(k)}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Status</span>
          <select value={status} onChange={(e) => setStatus(e.target.value)}>
            <option value="">Every status</option>
            {STATUSES.map((s) => (
              <option key={s} value={s}>
                {humanize(s)}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Camera</span>
          <select value={camera} onChange={(e) => setCamera(e.target.value)}>
            <option value="">Every camera</option>
            {(cameras.data ?? []).map((c) => (
              <option key={c.camera_id} value={c.camera_id}>
                {c.name} ({c.camera_id})
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>From</span>
          <input type="datetime-local" value={from} onChange={(e) => setFrom(e.target.value)} />
        </label>
        <label className="field">
          <span>To</span>
          <input type="datetime-local" value={to} onChange={(e) => setTo(e.target.value)} />
        </label>
        {filtered ? (
          <button
            type="button"
            className="btn btn-quiet"
            onClick={() => {
              setStatus("");
              setCamera("");
              setKind("");
              setFrom("");
              setTo("");
            }}
          >
            Clear the filters
          </button>
        ) : null}
      </form>
      <section className="panel" aria-label="Events">
        {state.error ? <ErrorNote message={state.error} onRetry={state.reload} /> : null}
        {state.loading && !state.data ? <Loading label="Loading events" /> : null}
        {state.data && shown.length === 0 ? (
          filtered ? (
            <Empty title="No event matches these filters">Widen the time window or clear a filter.</Empty>
          ) : (
            <Empty title="No events on this site yet">Each anomaly the pipeline raises appears here as soon as it is raised.</Empty>
          )
        ) : null}
        {shown.length ? (
          <>
            <p className="muted small">
              <span className="num">{shown.length}</span> {shown.length === 1 ? "event" : "events"}
              {all.length >= LIMIT ? `, from the newest ${LIMIT} the server returned` : ""}.
            </p>
            <div className="table-wrap">
            <table className="table events-table">
              <thead>
                <tr>
                  <th scope="col">Event</th>
                  <th scope="col">Camera</th>
                  <th scope="col">Footage time</th>
                  <th scope="col">Severity</th>
                  <th scope="col">Status</th>
                  <th scope="col">Tier</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((e) => (
                  <tr key={e.event_id}>
                    <td>
                      <Link to={`/investigate/events/${encodeURIComponent(e.event_id)}`}>{humanize(e.kind)}</Link>
                    </td>
                    <td>
                      <Link to={`/monitor/cameras/${encodeURIComponent(e.camera_id)}`}>{cameraName(e.camera_id) || e.camera_id}</Link>
                    </td>
                    <td className="num">{fmtDateTime(e.ts_start)}</td>
                    <td>
                      <SeverityBadge severity={e.severity} />
                    </td>
                    <td>
                      <EventStatusBadge status={e.status} />
                    </td>
                    <td className="num">{e.tier}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
          </>
        ) : null}
      </section>
    </div>
  );
}
