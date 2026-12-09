import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type ParallaxEvent } from "../api";
import { useSite } from "../cameras";
import { useSession } from "../session";
import { AsyncBlock, ClipButton, ClipPlayer, Empty, EventStatusBadge, KeyValue, Lightbox, PageHeader, SeverityBadge, Thumb } from "../components/ui";
import { useLiveTopic } from "../useLive";
import { fmtDateTime, fmtDuration, fmtPct, humanize, useAsync } from "../util";
import { isAcked } from "./LiveWall";

export default function EventPage() {
  const { id = "" } = useParams();
  const state = useAsync(() => api.event(id), [id]);
  const { cameraName, cameraLocation } = useSite();
  const [box, setBox] = useState<string | null>(null);
  const [watching, setWatching] = useState(false);
  const { canAct } = useSession();
  const [acking, setAcking] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useLiveTopic<ParallaxEvent>("event_update", (e) => {
    if (e?.event_id === id) state.setData(() => e);
  });

  const ack = async () => {
    setAcking(true);
    setErr(null);
    try {
      const e = await api.ack(id);
      state.setData(() => e);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setAcking(false);
    }
  };

  return (
    <div className="page">
      <PageHeader title={`Event ${id}`} sub={<Link to="/monitor/alerts">Back to the alerts</Link>} />
      <AsyncBlock state={state} empty={<Empty title="This event was not found." />} isEmpty={(e) => !e}>
        {(e) => {
          const caseId = typeof e.payload?.case_id === "string" ? e.payload.case_id : null;
          const acked = isAcked(e);
          const extra = Object.fromEntries(Object.entries(e.payload ?? {}).filter(([k]) => !["case_id", "acked_by"].includes(k)));
          return (
            <div className="event-detail">
              <section className="panel">
                <div className="event-title">
                  <h2>{humanize(e.kind)}</h2>
                  <SeverityBadge severity={e.severity} />
                  <EventStatusBadge status={e.status} />
                </div>
                <KeyValue
                  items={[
                    ["Camera", `${cameraName(e.camera_id)}${cameraLocation(e.camera_id) ? `, ${cameraLocation(e.camera_id)}` : ""}`],
                    ["Started", fmtDateTime(e.ts_start)],
                    ["Lasted", fmtDuration(e.ts_end - e.ts_start) || "Under a second"],
                    ["Raised by", `${humanize(e.source_module)}, tier ${e.tier}`],
                    ["Score", fmtPct(e.score)],
                    ["Frame", String(e.frame_idx)],
                  ]}
                />
                <div className="event-actions">
                  {caseId ? (
                    <Link className="btn btn-primary" to={`/investigate/cases/${encodeURIComponent(caseId)}`}>
                      Open case {caseId}
                    </Link>
                  ) : (
                    <span className="muted small">No case was opened for this event.</span>
                  )}
                  <ClipButton small={false} onClick={() => setWatching(true)} />
                  {acked ? (
                    <span className="acked-by">Acknowledged by {acked}</span>
                  ) : !canAct ? (
                    <span className="muted small">Not acknowledged yet</span>
                  ) : (
                    <button type="button" className="btn" onClick={ack} disabled={acking}>
                      {acking ? "Acknowledging" : "Acknowledge"}
                    </button>
                  )}
                </div>
                {err ? <p className="form-error">{err}</p> : null}
              </section>
              <section className="panel">
                <h2 className="panel-title">Evidence frames</h2>
                {e.evidence_refs.length === 0 ? (
                  <Empty title="No evidence frames were stored for this event." />
                ) : (
                  <div className="evidence-grid">
                    {e.evidence_refs.map((r) => (
                      <Thumb key={r} refId={r} alt={`Evidence frame ${r}`} className="thumb-lg" onClick={() => setBox(r)} />
                    ))}
                  </div>
                )}
              </section>
              <section className="panel">
                <h2 className="panel-title">Tracklets involved</h2>
                {e.tracklet_ids.length === 0 ? (
                  <p className="muted small">None recorded.</p>
                ) : (
                  <ul className="mono-list">
                    {e.tracklet_ids.map((t) => (
                      <li key={t}>{t}</li>
                    ))}
                  </ul>
                )}
                {Object.keys(extra).length > 0 ? (
                  <>
                    <h3 className="sub-title">Payload</h3>
                    <pre className="log-json">{JSON.stringify(extra, null, 2)}</pre>
                  </>
                ) : null}
              </section>
              {box ? <Lightbox refId={box} caption={`${humanize(e.kind)} on ${cameraName(e.camera_id)}`} onClose={() => setBox(null)} /> : null}
              {watching ? (
                <ClipPlayer subject={{ event_id: e.event_id }} caption={`${humanize(e.kind)} on ${cameraName(e.camera_id)}, ${fmtDateTime(e.ts_start)}`} onClose={() => setWatching(false)} />
              ) : null}
            </div>
          );
        }}
      </AsyncBlock>
    </div>
  );
}
