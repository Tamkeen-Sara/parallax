import { useEffect, useRef, useState } from "react";
import { api, type LiveMetrics } from "../../api";
import { useSite } from "../../cameras";
import { ErrorNote, KeyValue, Loading, PageHeader, Sparkline } from "../../components/ui";
import { fmtDateTime, fmtDuration, fmtNumber, fmtPct, fmtUsd, humanize, useAsync } from "../../util";

const HISTORY = 60;

interface Sample {
  fps: Record<string, number>;
  escalation: number;
  cost: number;
}

function queueTotal(q: LiveMetrics["queue"]): number {
  if (typeof q === "number") return q;
  return Object.values(q ?? {}).reduce((a, b) => a + (Number(b) || 0), 0);
}

export default function SystemPage() {
  const metrics = useAsync(() => api.metrics(), [], 2000);
  const verify = useAsync(() => api.logVerify(), [], 15000);
  const { health, cameraName } = useSite();
  const [history, setHistory] = useState<Sample[]>([]);
  const lastRef = useRef<LiveMetrics | undefined>(undefined);

  useEffect(() => {
    const m = metrics.data;
    if (!m || m === lastRef.current) return;
    lastRef.current = m;
    setHistory((h) => [...h.slice(-(HISTORY - 1)), { fps: m.fps ?? {}, escalation: m.escalation_rate ?? 0, cost: m.api_cost_usd ?? 0 }]);
  }, [metrics.data]);

  const m = metrics.data;
  const h = health.data;
  const v = verify.data;
  const tierTotal = Object.values(m?.tier_counts ?? {}).reduce((a, b) => a + b, 0) || 1;
  const latMax = Math.max(1, ...Object.values(m?.latency_ms ?? {}));

  return (
    <div className="page">
      <PageHeader title="System" sub="Pipeline throughput, escalation and cost, refreshed every two seconds." />
      <div className="sys-top">
        <section className={`panel chain ${v ? (v.ok ? "chain-ok" : "chain-bad") : ""}`}>
          <h2 className="panel-title">Event log integrity</h2>
          {v ? (
            <>
              <p className="chain-state">{v.ok ? "Hash chain intact" : `Chain broken at record ${v.broken_at}`}</p>
              <p className="muted small">
                {v.records.toLocaleString()} records checked.{" "}
                {v.ok ? "No record has been altered, removed or reordered." : "Records after this point cannot be trusted for replay."}
              </p>
            </>
          ) : verify.error ? (
            <ErrorNote message={verify.error} onRetry={verify.reload} />
          ) : (
            <Loading label="Verifying" />
          )}
          <button type="button" className="btn btn-small" onClick={verify.reload}>
            Verify now
          </button>
        </section>
        <section className="panel">
          <h2 className="panel-title">Server</h2>
          {h ? (
            <KeyValue
              items={[
                ["Status", humanize(h.status)],
                ["Site", h.site],
                ["Cameras", String(h.cameras)],
                ["Pipeline", h.running ? "Running" : h.finished ? "Footage finished" : "Paused"],
                ["Uptime", fmtDuration(h.uptime_s)],
                ["Footage time", h.sim_time ? fmtDateTime(h.sim_time) : "Live"],
              ]}
            />
          ) : health.error ? (
            <ErrorNote message={health.error} onRetry={health.reload} />
          ) : (
            <Loading />
          )}
        </section>
        <section className="panel stat-panel">
          <h2 className="panel-title">Escalation and cost</h2>
          {m ? (
            <div className="stats">
              <div className="stat">
                <span className="stat-label">Escalation rate</span>
                <span className={`stat-value num${m.escalation_rate > 0.3 ? " tone-warn" : ""}`}>{fmtPct(m.escalation_rate, 1)}</span>
                <Sparkline values={history.map((s) => s.escalation)} label="Escalation rate over the last two minutes" />
              </div>
              <div className="stat">
                <span className="stat-label">API cost so far</span>
                <span className="stat-value num">{fmtUsd(m.api_cost_usd)}</span>
                <Sparkline values={history.map((s) => s.cost)} label="API cost over the last two minutes" />
              </div>
              <div className="stat">
                <span className="stat-label">Queued for reasoning</span>
                <span className="stat-value num">{queueTotal(m.queue)}</span>
              </div>
            </div>
          ) : metrics.error ? (
            <ErrorNote message={metrics.error} onRetry={metrics.reload} />
          ) : (
            <Loading />
          )}
        </section>
      </div>

      {m ? (
        <div className="sys-grid">
          <section className="panel">
            <h2 className="panel-title">Throughput per camera</h2>
            {Object.keys(m.fps ?? {}).length === 0 ? (
              <p className="muted small">No camera is processing frames.</p>
            ) : (
              <table className="table">
                <thead>
                  <tr>
                    <th>Camera</th>
                    <th className="col-num">Frames per second</th>
                    <th className="col-num">Frames</th>
                    <th>Last two minutes</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(m.fps).map(([cam, fps]) => (
                    <tr key={cam}>
                      <td>{cameraName(cam)}</td>
                      <td className="col-num num">{fps.toFixed(1)}</td>
                      <td className="col-num num">{typeof m.frames === "object" ? fmtNumber(m.frames?.[cam]) : ""}</td>
                      <td>
                        <Sparkline values={history.map((s) => s.fps[cam] ?? 0)} label={`Frames per second for ${cameraName(cam)}`} width={140} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>
          <section className="panel">
            <h2 className="panel-title">Decisions by tier</h2>
            <p className="muted small">Tier 1 flags, tier 2 confirms or closes, tier 3 is the reasoning agent.</p>
            <div className="bars">
              {Object.entries(m.tier_counts ?? {}).map(([tier, n]) => (
                <div key={tier} className="bar-row">
                  <span className="bar-label">{humanize(tier.replace(/^tier_?/i, "Tier "))}</span>
                  <span className="bar-track">
                    <span className="bar-fill" style={{ width: `${(n / tierTotal) * 100}%` }} />
                  </span>
                  <span className="bar-value num">{n.toLocaleString()}</span>
                </div>
              ))}
            </div>
          </section>
          <section className="panel">
            <h2 className="panel-title">Latency per stage</h2>
            <p className="muted small">Mean milliseconds per call.</p>
            <div className="bars">
              {Object.entries(m.latency_ms ?? {}).map(([stage, ms]) => (
                <div key={stage} className="bar-row">
                  <span className="bar-label">{humanize(stage)}</span>
                  <span className="bar-track">
                    <span className={`bar-fill ${ms > 1000 ? "slow" : ""}`} style={{ width: `${(ms / latMax) * 100}%` }} />
                  </span>
                  <span className="bar-value num">{ms >= 100 ? Math.round(ms).toLocaleString() : ms.toFixed(1)} ms</span>
                </div>
              ))}
            </div>
          </section>
        </div>
      ) : null}
    </div>
  );
}
