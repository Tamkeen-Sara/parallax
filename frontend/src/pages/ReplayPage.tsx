import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, clipUrl, type IdentityPath, type SiteLayout } from "../api";
import { useSite } from "../cameras";
import { ClipButton, Empty, ErrorNote, Loading, PageHeader } from "../components/ui";
import { buildReplay } from "../replay";
import { deferred3D } from "../three/Deferred3D";
import { useReducedMotion } from "../three/palette";
import type { Trail } from "../three/SiteScene";
import { fmtDateTime, fmtDuration, useAsync } from "../util";

// Investigate, trajectory replay (/investigate/people/:gid/replay): one identity's sightings played
// back over time on the site in 3D. Where a camera has a model the person walks its ground path;
// elsewhere the camera they are on lights up, and between cameras the page says where they went.

const SiteScene = deferred3D(() => import("../three/SiteScene"));
const SPEEDS = [1, 5, 20, 60];

/** The same replay from above, for a browser without WebGL. */
function FlatTrail({ layout, trail, active }: { layout: SiteLayout; trail: Trail; active: string | null }) {
  const xs = [...layout.cameras.map((c) => c.x), ...trail.points.map((p) => p[0])];
  const zs = [...layout.cameras.map((c) => c.z), ...trail.points.map((p) => p[1])];
  if (xs.length === 0) {
    // A site without camera positions (no site model or floor plan yet) has nothing to place.
    return (
      <p className="muted small replay-flat-none">
        This site has no camera positions or floor plan yet, so the path cannot be drawn from above. The list of sightings shows it camera by camera.
      </p>
    );
  }
  const pad = 10;
  const [x0, x1, z0, z1] = [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...zs) - pad, Math.max(...zs) + pad];
  const line = (pts: [number, number][]) => pts.map((p) => p.join(",")).join(" ");
  return (
    <svg className="site3d-flat replay-flat" viewBox={`${x0} ${z0} ${x1 - x0} ${z1 - z0}`} role="img" aria-label="The replayed path seen from above">
      <polyline points={line(trail.points)} className="replay-flat-all" />
      {trail.passed > 1 ? <polyline points={line(trail.points.slice(0, trail.passed))} className="replay-flat-walked" /> : null}
      {layout.cameras.map((c) => (
        <g key={c.camera_id} className={`site3d-flat-cam${active === c.camera_id ? " on" : ""}`}>
          <circle cx={c.x} cy={c.z} r={2.5} />
          <text x={c.x + 3.5} y={c.z + 1.2}>
            {c.camera_id}
          </text>
        </g>
      ))}
      {trail.marker ? <circle cx={trail.marker[0]} cy={trail.marker[1]} r={2} className="replay-flat-marker" /> : null}
    </svg>
  );
}

/** With no camera position to place a marker at, play the real clip of whichever sighting the
 * playhead is on, instead of leaving the stage with nothing to look at. Muted and looped since the
 * footage-time slider can move faster or slower than the clip's own length. The server cuts the
 * clip on first request, which can take real seconds on a long sighting, so this says so instead
 * of leaving a blank player that reads as stuck; a video element also gives no reason for a
 * failure on its own, so on error the reason is read back from the API, the same way ClipPlayer
 * does for the lightbox clip view. */
function ClipStage({ trackletId }: { trackletId: string }) {
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [message, setMessage] = useState("");
  const url = clipUrl({ tracklet_id: trackletId });
  const onError = async () => {
    setState("error");
    try {
      const res = await fetch(url, { headers: { Accept: "application/json" } });
      const body = await res.json();
      setMessage(typeof body?.detail === "string" ? body.detail : `The clip could not be loaded (${res.status}).`);
    } catch {
      setMessage("The clip could not be loaded. Check that the backend is running.");
    }
  };
  if (state === "error") {
    return (
      <p className="muted small replay-flat-none">
        {message} The sighting is still recorded; only the footage to play it back from is missing.
      </p>
    );
  }
  return (
    <>
      {state === "loading" ? <Loading label="Cutting the clip from the recording" /> : null}
      <video
        key={trackletId}
        className="replay-clip-stage"
        src={url}
        autoPlay
        muted
        loop
        playsInline
        onCanPlay={() => setState("ready")}
        onError={onError}
        hidden={state !== "ready"}
      />
    </>
  );
}

export default function ReplayPage() {
  const { gid = "" } = useParams();
  const { cameraName } = useSite();
  const reduce = useReducedMotion();
  const path = useAsync<IdentityPath>(() => api.identityPath(gid), [gid]);
  const layout = useAsync<SiteLayout>(() => api.siteLayout(), []);
  const replay = useMemo(() => (path.data ? buildReplay(path.data) : null), [path.data]);
  const [t, setT] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(5);
  const [clip, setClip] = useState<string | null>(null);
  const last = useRef<number | null>(null);

  useEffect(() => {
    if (replay) setT(replay.t0);
  }, [replay]);

  // The playhead moves in footage seconds at the chosen speed; it stops at the end.
  useEffect(() => {
    if (!playing || !replay) return;
    let frame = 0;
    const step = (now: number) => {
      const dt = last.current === null ? 0 : (now - last.current) / 1000;
      last.current = now;
      setT((cur) => {
        const next = Math.min(replay.t1, (cur ?? replay.t0) + dt * speed);
        if (next >= replay.t1) setPlaying(false);
        return next;
      });
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => {
      cancelAnimationFrame(frame);
      last.current = null;
    };
  }, [playing, replay, speed]);

  const now = replay && t !== null ? replay.at(t) : null;
  const trail: Trail | null = replay && now ? { points: replay.points.map((p) => [p.x, p.z]), passed: now.passed, marker: now.marker, label: gid } : null;
  const active = now?.segment && !now.marker ? now.segment.camera_id : null;
  const where = !now
    ? ""
    : now.segment
      ? now.marker
        ? `On ${cameraName(now.segment.camera_id)}, placed on the ground from its camera model.`
        : `On ${cameraName(now.segment.camera_id)}, which has no camera model, so the camera is lit instead of a position.`
      : now.move
        ? `Between cameras: left ${cameraName(now.move.from_camera)}, reaches ${cameraName(now.move.to_camera)} ${fmtDuration(now.move.arrived_ts - (t ?? 0))} later.`
        : "Not seen by any camera at this moment.";
  const segs = path.data?.segments ?? [];
  const error = path.error ?? layout.error;

  return (
    <div className="page">
      <PageHeader
        title={`Replay of ${gid}`}
        sub={
          <>
            Every sighting of this identity played back over time on the site. <Link to={`/investigate/people/${encodeURIComponent(gid)}`}>Back to the identity</Link>
          </>
        }
      />
      {error ? <ErrorNote message={error} onRetry={() => (path.error ? path.reload() : layout.reload())} /> : null}
      {(path.loading && !path.data) || (layout.loading && !layout.data) ? <Loading label="Loading the path" /> : null}
      {path.data && !segs.length ? <Empty title="No sightings to replay">This identity has no sightings stored on this site yet.</Empty> : null}
      {replay && layout.data && trail && t !== null ? (
        <div className="site3d-grid">
          <section className="site3d-stage" aria-label="Replay on the site in 3D">
            {clip ? (
              <>
                <ClipStage trackletId={clip} />
                <button type="button" className="btn btn-small replay-clip-back" onClick={() => setClip(null)}>
                  Back to the trajectory
                </button>
              </>
            ) : now?.segment && !now.marker ? (
              // This sighting's camera has no ground path to place a marker from (no camera model),
              // so there is nothing a 3D or flat view could draw for this moment: play its own clip.
              <ClipStage trackletId={now.segment.tracklet_id} />
            ) : (
              <SiteScene layout={layout.data} tracks={{}} alerts={[]} focus={null} onPick={() => undefined} trail={trail} active={active} fallback={<FlatTrail layout={layout.data} trail={trail} active={active} />} />
            )}
            <div className="site3d-overlay">
              <span className="num">{fmtDateTime(t)}</span>
              <span>{where}</span>
            </div>
          </section>
          <aside className="site3d-side">
            <section className="panel replay-controls" aria-label="Playback">
              <div className="replay-buttons">
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    if (t >= replay.t1) setT(replay.t0);
                    setClip(null);
                    setPlaying((p) => !p);
                  }}
                >
                  {playing ? "Pause" : t >= replay.t1 ? "Play again" : "Play"}
                </button>
                <label className="field inline">
                  <span>Speed</span>
                  <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                    {SPEEDS.map((s) => (
                      <option key={s} value={s}>
                        {s} times
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <label className="field">
                <span>Footage time</span>
                <input
                  type="range"
                  min={replay.t0}
                  max={replay.t1}
                  step={0.5}
                  value={t}
                  onChange={(e) => {
                    setPlaying(false);
                    setClip(null);
                    setT(Number(e.target.value));
                  }}
                  aria-valuetext={fmtDateTime(t)}
                />
              </label>
              {reduce ? <p className="muted small">Reduced motion is on: the camera does not orbit, and the playhead moves only when you play or drag it.</p> : null}
            </section>
            <section className="panel">
              <h2>Sightings</h2>
              <ol className="replay-segs">
                {segs.map((s) => (
                  <li key={s.tracklet_id} className={now?.segment?.tracklet_id === s.tracklet_id ? "on" : ""}>
                    <button
                      type="button"
                      className="linklike"
                      onClick={() => {
                        setPlaying(false);
                        setClip(null);
                        setT(s.start_ts);
                      }}
                    >
                      {cameraName(s.camera_id)}
                    </button>{" "}
                    <span className="muted small num">
                      {fmtDateTime(s.start_ts)}, {fmtDuration(s.end_ts - s.start_ts)}
                    </span>
                    {s.ground_path ? null : <span className="muted small"> (no camera model)</span>}{" "}
                    <ClipButton
                      onClick={() => {
                        setPlaying(false);
                        setClip(s.tracklet_id);
                      }}
                    />
                  </li>
                ))}
              </ol>
              {path.data?.moves.length ? (
                <p className="muted small">
                  {path.data.moves.length} {path.data.moves.length === 1 ? "move" : "moves"} between cameras, the shortest taking{" "}
                  {fmtDuration(Math.min(...path.data.moves.map((m) => m.transit_s)))}.
                </p>
              ) : null}
              {path.data?.ground_note ? <p className="muted small">{path.data.ground_note}.</p> : null}
              <p className="muted small">Positions: {path.data?.source}.</p>
            </section>
          </aside>
        </div>
      ) : null}
    </div>
  );
}
