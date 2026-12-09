import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, streamUrl, type ParallaxEvent, type SiteLayout } from "../api";
import { useSite } from "../cameras";
import { ErrorNote, Loading, PageHeader, SeverityBadge } from "../components/ui";
import { isAcked } from "./LiveWall";
import { deferred3D } from "../three/Deferred3D";
import type { SiteAlert } from "../three/SiteScene";
import { useLiveTopic, type AlertMessage, type TracksMessage } from "../useLive";
import { fmtDateTime, humanize } from "../util";

const SiteScene = deferred3D(() => import("../three/SiteScene"));

// Tracks older than this (wall clock) are dropped, so a camera that stopped sending shows no one.
const TRACK_TTL_MS = 5000;

interface OpenAlert extends SiteAlert {
  kind: string;
  severity: ParallaxEvent["severity"];
  ts: number;
}

// The same rule as the alert queue: acknowledged, closed as normal and resolved events are handled.
function isOpen(e: ParallaxEvent): boolean {
  return !isAcked(e) && e.status !== "closed_normal" && e.status !== "resolved";
}

/** Open alerts: read once from the server, then kept current from the live feed. */
function useOpenAlerts(): { alerts: OpenAlert[] | null; error: string | null; reload: () => void } {
  const [alerts, setAlerts] = useState<OpenAlert[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => {
    setError(null);
    api
      .events({ status: "open", limit: 200 })
      .then((list) => setAlerts(list.filter(isOpen).map((e) => ({ event_id: e.event_id, camera_id: e.camera_id, kind: e.kind, severity: e.severity, ts: e.ts_start }))))
      .catch((e: Error) => setError(e.message));
  }, []);
  useEffect(load, [load]);
  useLiveTopic<AlertMessage>("alert", (a) =>
    setAlerts((prev) => [{ event_id: a.event_id, camera_id: a.camera_id, kind: a.kind, severity: a.severity, ts: a.ts }, ...(prev ?? []).filter((x) => x.event_id !== a.event_id)]),
  );
  useLiveTopic<ParallaxEvent>("event_update", (e) => {
    if (!isOpen(e)) setAlerts((prev) => (prev ?? []).filter((x) => x.event_id !== e.event_id));
  });
  return { alerts, error, reload: load };
}

/** The newest tracks of each camera from the live feed, without ones that went quiet. */
function useLiveTracks(): Record<string, TracksMessage> {
  const [tracks, setTracks] = useState<Record<string, TracksMessage & { at: number }>>({});
  useLiveTopic<TracksMessage>("tracks", (m) => setTracks((prev) => ({ ...prev, [m.camera_id]: { ...m, at: Date.now() } })));
  useEffect(() => {
    const id = setInterval(() => {
      const now = Date.now();
      setTracks((prev) => {
        const kept = Object.fromEntries(Object.entries(prev).filter(([, m]) => now - m.at < TRACK_TTL_MS));
        return Object.keys(kept).length === Object.keys(prev).length ? prev : kept;
      });
    }, 1000);
    return () => clearInterval(id);
  }, []);
  return tracks;
}

/** The site from above, for a browser without WebGL and while the 3D view loads. */
function FlatPlan({ layout, alerts, focus, onPick }: { layout: SiteLayout; alerts: Set<string>; focus: string | null; onPick: (id: string) => void }) {
  const xs = layout.cameras.map((c) => c.x).concat(layout.plan?.floors.flatMap((f) => [f.x0, f.x1]) ?? []);
  const zs = layout.cameras.map((c) => c.z).concat(layout.plan?.floors.flatMap((f) => [f.z0, f.z1]) ?? []);
  const pad = 6;
  const [x0, x1, z0, z1] = [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...zs) - pad, Math.max(...zs) + pad];
  return (
    <svg className="site3d-flat" viewBox={`${x0} ${z0} ${x1 - x0} ${z1 - z0}`} role="img" aria-label={`Plan of site ${layout.site_id} from above, with ${layout.cameras.length} cameras`}>
      {layout.plan?.rooms.map((r) => <rect key={r.name} x={r.x0} y={r.z0} width={r.x1 - r.x0} height={r.z1 - r.z0} className="site3d-flat-room" />)}
      {layout.plan?.walls.map((w, i) => <line key={i} x1={w.x1} y1={w.z1} x2={w.x2} y2={w.z2} className="site3d-flat-wall" />)}
      {layout.cameras.map((c) => {
        const r = Math.max(1, (x1 - x0) / 90);
        return (
          <g key={c.camera_id} className={`site3d-flat-cam${c.on_site === false ? " off" : ""}${alerts.has(c.camera_id) ? " alert" : ""}${focus === c.camera_id ? " on" : ""}`} onClick={() => onPick(c.camera_id)}>
            <line x1={c.x} y1={c.z} x2={c.x - Math.sin(c.yaw_rad) * 5 * r} y2={c.z - Math.cos(c.yaw_rad) * 5 * r} />
            <circle cx={c.x} cy={c.z} r={1.4 * r} />
            <text x={c.x + 2 * r} y={c.z - 2 * r} fontSize={3 * r}>
              {c.camera_id}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export default function SiteViewPage() {
  const { cameraName } = useSite();
  const [layout, setLayout] = useState<SiteLayout | null>(null);
  const [layoutError, setLayoutError] = useState<string | null>(null);
  // A link such as /monitor/site?camera=G339 (from a camera page) opens with that camera in view.
  const [params] = useSearchParams();
  const [focus, setFocus] = useState<string | null>(params.get("camera"));
  const [meshError, setMeshError] = useState<string | null>(null);
  const onMeshError = useCallback((m: string) => setMeshError(m), []);
  const { alerts, error: alertError, reload } = useOpenAlerts();
  const tracks = useLiveTracks();
  const loadLayout = useCallback(() => {
    setLayoutError(null);
    api
      .siteLayout()
      .then(setLayout)
      .catch((e: Error) => setLayoutError(e.message));
  }, []);
  useEffect(loadLayout, [loadLayout]);
  const alerting = useMemo(() => new Set((alerts ?? []).map((a) => a.camera_id)), [alerts]);
  const focused = layout?.cameras.find((c) => c.camera_id === focus) ?? null;
  const inView = Object.values(tracks).reduce((n, m) => n + m.tracks.length, 0);

  return (
    <div className="page site3d-page">
      <PageHeader
        title="Site in 3D"
        sub="Every camera where it stands, the people it sees now and the alerts that need a decision. Click a camera to fly to it and open its live feed."
      />
      {layoutError ? <ErrorNote message={layoutError} onRetry={loadLayout} /> : null}
      {!layout && !layoutError ? <Loading label="Loading the site layout" /> : null}
      {layout && layout.cameras.length === 0 ? (
        <div className="empty-state">
          <h2>No camera has a position on this site yet</h2>
          <p className="muted">
            The 3D view places cameras from KRTD camera models or from a floor plan file (spatial.camera_models or spatial.layout_file in the site file). Once
            either is set, the cameras, the people they see and open alerts appear here.
          </p>
        </div>
      ) : null}
      {layout && layout.cameras.length ? (
        <div className="site3d-grid">
          <section className="site3d-stage" aria-label="Site in 3D">
            <SiteScene
              layout={layout}
              tracks={tracks}
              alerts={alerts ?? []}
              focus={focus}
              onPick={setFocus}
              onMeshError={onMeshError}
              fallback={<FlatPlan layout={layout} alerts={alerting} focus={focus} onPick={setFocus} />}
            />
            <div className="site3d-overlay">
              <span>{layout.kind === "krtd" ? "Positions from the site's camera models" : "Floor plan of the site"}</span>
              <span className="num">{inView} in view now</span>
            </div>
            {focused ? (
              <section className="site3d-feed" aria-label={`Live feed of ${focused.name}`}>
                <div className="site3d-feed-top">
                  <div>
                    <strong>{cameraName(focused.camera_id) || focused.name}</strong> <span className="mono muted">{focused.camera_id}</span>
                  </div>
                  <button type="button" className="btn btn-small" onClick={() => setFocus(null)}>
                    Back to the site
                  </button>
                </div>
                {focused.on_site === false ? (
                  <p className="muted small">This camera is on the floor plan but this site does not stream it, so it has no feed here.</p>
                ) : (
                  <img key={focused.camera_id} src={streamUrl(focused.camera_id)} alt={`Live feed of camera ${focused.camera_id}`} className="site3d-feed-img" />
                )}
                <Link to={`/monitor/cameras/${encodeURIComponent(focused.camera_id)}`} className="small">
                  Open the camera page
                </Link>
              </section>
            ) : null}
          </section>
          <aside className="site3d-side">
            <section className="panel">
              <h2>Needs a decision</h2>
              {alertError ? <ErrorNote message={alertError} onRetry={reload} /> : null}
              {alerts === null && !alertError ? <Loading label="Loading alerts" /> : null}
              {alerts && alerts.length === 0 ? <p className="muted small">No open alerts. New ones appear here and pulse at their camera.</p> : null}
              <ol className="site3d-alerts">
                {(alerts ?? []).slice(0, 8).map((a) => (
                  <li key={a.event_id}>
                    <button type="button" className="site3d-alert" onClick={() => setFocus(a.camera_id)}>
                      <span className="site3d-alert-top">
                        <strong>{humanize(a.kind)}</strong>
                        <SeverityBadge severity={a.severity} />
                      </span>
                      <span className="muted small">
                        {cameraName(a.camera_id)}, <span className="num">{fmtDateTime(a.ts)}</span>
                      </span>
                    </button>
                    <Link to={`/investigate/events/${encodeURIComponent(a.event_id)}`} className="small">
                      Open the evidence
                    </Link>
                  </li>
                ))}
              </ol>
            </section>
            <section className="panel">
              <h2>Cameras</h2>
              <ul className="site3d-cams">
                {layout.cameras.filter((c) => c.on_site !== false).map((c) => (
                  <li key={c.camera_id}>
                    <button type="button" aria-pressed={focus === c.camera_id} onClick={() => setFocus(c.camera_id)}>
                      <span>{cameraName(c.camera_id) || c.name}</span>
                      <span className="mono muted">
                        {c.camera_id}
                        {tracks[c.camera_id] ? `, ${tracks[c.camera_id].tracks.length} in view` : ""}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
              {layout.cameras.some((c) => c.on_site === false) ? (
                <p className="muted small">The plan also shows cameras this site does not stream; they are drawn faded and have no feed.</p>
              ) : null}
              {layout.without_position.length ? (
                <p className="muted small">
                  No position yet for {layout.without_position.join(", ")}; they appear on the live wall but not here.
                </p>
              ) : null}
              {layout.mesh_note || meshError ? (
                <p className="muted small">No buildings drawn: {meshError ?? layout.mesh_note}.</p>
              ) : null}
              {layout.mesh?.credit && !meshError ? <p className="muted small">Buildings: {layout.mesh.credit}.</p> : null}
              <p className="muted small">Layout from the {layout.source}.</p>
            </section>
          </aside>
        </div>
      ) : null}
    </div>
  );
}
