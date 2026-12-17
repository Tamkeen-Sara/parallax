import { useState } from "react";
import { Link } from "react-router-dom";
import { api, type AttireAnalysis, type AttireReport, type AttireScope, type AttireStratum } from "../../api";
import { AsyncBlock, Empty, PageHeader } from "../../components/ui";
import { fmtDateTime, fmtNumber, fmtPct, humanize, useAsync } from "../../util";

type Scope = "in_window" | "cumulative";
type MetricKey = "abstention_rate" | "ambiguous_rate" | "wrong_id_rate" | "mean_reliability" | "new_provisional_ids_per_hour";

interface Point {
  value: number | null;
  low: number | null;
  high: number | null;
}

const METRICS: { key: MetricKey; label: string; percent: boolean }[] = [
  { key: "abstention_rate", label: "Abstention rate", percent: true },
  { key: "ambiguous_rate", label: "Ambiguous rate", percent: true },
  { key: "wrong_id_rate", label: "Wrong id rate (where gold exists)", percent: true },
  { key: "mean_reliability", label: "Mean reliability", percent: false },
  { key: "new_provisional_ids_per_hour", label: "New provisional ids per hour", percent: false },
];

const SERIES: { stratum: "concealing" | "open"; label: string; className: string }[] = [
  { stratum: "concealing", label: "Concealing attire", className: "trend-line trend-a" },
  { stratum: "open", label: "Open attire", className: "trend-line trend-b" },
];

function point(s: AttireStratum, key: MetricKey): Point {
  if (key === "new_provisional_ids_per_hour") return { value: s.new_provisional_ids_per_hour, low: null, high: null };
  const m = s[key];
  return { value: m.value, low: m.low, high: m.high };
}

function show(p: Point, percent: boolean): string {
  if (p.value === null || p.value === undefined) return "no data";
  const f = (v: number) => (percent ? fmtPct(v, 1) : fmtNumber(v, 2));
  return p.low === null || p.high === null ? f(p.value) : `${f(p.value)} (${f(p.low)} to ${f(p.high)})`;
}

const W = 640;
const H = 220;
const PAD = { l: 44, r: 12, t: 12, b: 26 };

function TrendChart({ reports, scope, metric }: { reports: AttireReport[]; scope: Scope; metric: (typeof METRICS)[number] }) {
  const xs = reports.map((r) => r.ts);
  const values = SERIES.flatMap((s) => reports.map((r) => point(r[scope].strata[s.stratum], metric.key).value)).filter((v): v is number => typeof v === "number");
  const highs = SERIES.flatMap((s) => reports.map((r) => point(r[scope].strata[s.stratum], metric.key).high)).filter((v): v is number => typeof v === "number");
  if (reports.length < 2 || values.length === 0) {
    return <p className="muted small">A trend needs at least two reports with data in the chosen scope.</p>;
  }
  const top = Math.max(metric.percent ? 0.05 : 0.1, ...values, ...highs);
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const sx = (x: number) => PAD.l + ((x - x0) / Math.max(1e-9, x1 - x0)) * (W - PAD.l - PAD.r);
  const sy = (v: number) => H - PAD.b - (v / top) * (H - PAD.t - PAD.b);
  const ticks = [0, top / 2, top];
  return (
    <svg className="trend" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${metric.label} over time for concealing and open attire`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={PAD.l} x2={W - PAD.r} y1={sy(t)} y2={sy(t)} className="trend-grid" />
          <text x={PAD.l - 6} y={sy(t) + 4} textAnchor="end" className="trend-label">
            {metric.percent ? fmtPct(t, 0) : fmtNumber(t, 1)}
          </text>
        </g>
      ))}
      <text x={PAD.l} y={H - 6} className="trend-label">
        {fmtDateTime(x0)}
      </text>
      <text x={W - PAD.r} y={H - 6} textAnchor="end" className="trend-label">
        {fmtDateTime(x1)}
      </text>
      {SERIES.map((s) => {
        const pts = reports
          .map((r) => ({ x: r.ts, p: point(r[scope].strata[s.stratum], metric.key) }))
          .filter((d) => typeof d.p.value === "number") as { x: number; p: Point & { value: number } }[];
        return (
          <g key={s.stratum}>
            {pts.map((d) =>
              d.p.low !== null && d.p.high !== null ? (
                <line key={`ci${d.x}`} x1={sx(d.x)} x2={sx(d.x)} y1={sy(d.p.low)} y2={sy(d.p.high)} className={`trend-ci ${s.className}`} />
              ) : null,
            )}
            <polyline points={pts.map((d) => `${sx(d.x).toFixed(1)},${sy(d.p.value).toFixed(1)}`).join(" ")} className={s.className} />
            {pts.map((d) => (
              <circle key={`pt${d.x}`} cx={sx(d.x)} cy={sy(d.p.value)} r="2.6" className={`trend-dot ${s.className}`} />
            ))}
          </g>
        );
      })}
    </svg>
  );
}

function Legend() {
  return (
    <p className="trend-legend small">
      <span className="trend-key trend-a">Concealing attire (solid line)</span>
      <span className="trend-key trend-b">Open attire (dashed line)</span>
      <span className="muted">Vertical bars are 95 percent confidence intervals.</span>
    </p>
  );
}

function TrendTable({ reports, scope, metric }: { reports: AttireReport[]; scope: Scope; metric: (typeof METRICS)[number] }) {
  const rows = [...reports].reverse();
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Site time</th>
            <th className="col-num">Concealing tracklets</th>
            <th className="col-num">Open tracklets</th>
            <th className="col-num">Tag unknown</th>
            <th>{metric.label}, concealing</th>
            <th>{metric.label}, open</th>
            <th>Difference</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const sc = r[scope];
            const diff = metric.key in sc.concealing_minus_open ? sc.concealing_minus_open[metric.key] : null;
            return (
              <tr key={r.report_id}>
                <td>{fmtDateTime(r.ts)}</td>
                <td className="col-num">{sc.strata.concealing.tracklets}</td>
                <td className="col-num">{sc.strata.open.tracklets}</td>
                <td className="col-num">{fmtPct(sc.unknown_tag_share, 0)}</td>
                <td>{show(point(sc.strata.concealing, metric.key), metric.percent)}</td>
                <td>{show(point(sc.strata.open, metric.key), metric.percent)}</td>
                <td>{diff ? `${fmtPct(diff.diff, 1)}${diff.significant ? " (interval excludes 0)" : " (not clear)"}` : "needs both groups"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Channels({ scope }: { scope: AttireScope }) {
  const rows = (["concealing", "open", "unknown"] as const).filter((k) => scope.strata[k].tracklets > 0);
  if (rows.length === 0) return <p className="muted small">No tracklets yet.</p>;
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Group</th>
            <th className="col-num">Tracklets</th>
            <th className="col-num">Appearance available</th>
            <th className="col-num">Appearance mean score</th>
            <th className="col-num">Gait available</th>
            <th className="col-num">Gait mean score</th>
            <th>Weakest channel</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((k) => {
            const s = scope.strata[k];
            return (
              <tr key={k}>
                <td>{k === "unknown" ? "Tag unknown" : humanize(`${k} attire`)}</td>
                <td className="col-num">{s.tracklets}</td>
                <td className="col-num">{fmtPct(s.channels.appearance.availability, 0)}</td>
                <td className="col-num">{fmtNumber(s.channels.appearance.mean_score, 2)}</td>
                <td className="col-num">{fmtPct(s.channels.gait.availability, 0)}</td>
                <td className="col-num">{fmtNumber(s.channels.gait.mean_score, 2)}</td>
                <td>{s.channels.weakest ? humanize(s.channels.weakest) : ""}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Body({ data }: { data: AttireAnalysis }) {
  const [scope, setScope] = useState<Scope>("in_window");
  const [metricKey, setMetricKey] = useState<MetricKey>("abstention_rate");
  const metric = METRICS.find((m) => m.key === metricKey) ?? METRICS[0];
  const reports = [...data.reports].sort((a, b) => a.ts - b.ts);
  const latest = reports[reports.length - 1];
  return (
    <>
      <section className="panel">
        <div className="trend-controls">
          <label className="field inline">
            <span>Measure</span>
            <select value={metricKey} onChange={(e) => setMetricKey(e.target.value as MetricKey)}>
              {METRICS.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>
          <label className="field inline">
            <span>Covers</span>
            <select value={scope} onChange={(e) => setScope(e.target.value as Scope)}>
              <option value="in_window">{`Each ${data.interval_minutes} minute window alone`}</option>
              <option value="cumulative">Everything so far</option>
            </select>
          </label>
        </div>
        <TrendChart reports={reports} scope={scope} metric={metric} />
        <Legend />
        <TrendTable reports={reports} scope={scope} metric={metric} />
      </section>
      <section className="panel">
        <h2 className="panel-title">Weakest evidence channel, latest report</h2>
        <p className="muted small">
          A channel is rated by how often it produced a score and how high the scores were in each group. It points to where the repair work should look. It is not proof of a cause.
        </p>
        <Channels scope={latest[scope]} />
      </section>
    </>
  );
}

export default function ConcealingPage() {
  const state = useAsync(() => api.attireAnalysis(), [], 30000);
  return (
    <div className="page">
      <PageHeader
        title="Attire analysis"
        sub="How identity matching performs for people in concealing garments compared with open attire, measured on a schedule in site time. This is an evaluation view only: nothing here changes how anyone is matched, searched or alerted on."
      />
      <AsyncBlock
        state={state}
        empty={
          <Empty title={state.data?.reports.length ? "No clothing coverage labels on this site yet" : "No reports yet"}>
            {state.data?.reports.length ? (
              <>
                This site has not been through the attire annotation pass, so every tracklet is tagged unknown and there is
                nothing to compare concealing against open attire with yet. This is expected on a site that has not been
                labelled, not a fault with the pipeline; see <Link to="/label/studies">Label</Link> to run that pass.
              </>
            ) : (
              <>A report is written every {state.data?.interval_minutes ?? 30} minutes of site time while the pipeline runs or replays footage.</>
            )}
          </Empty>
        }
        isEmpty={(d) => d.reports.length === 0 || d.reports.every((r) => r.cumulative.labelled_tracklets === 0)}
      >
        {(d) => (
          <>
            <p className="note small">{d.limit_note}</p>
            <Body data={d} />
          </>
        )}
      </AsyncBlock>
    </div>
  );
}
