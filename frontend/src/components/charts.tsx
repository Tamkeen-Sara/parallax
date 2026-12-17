// Small pieces shared by the Insights and Results screens: the provenance footnote every
// analytic carries, an in-cell bar for tables, a headline figure, and the plot a results table
// draws when it declares a chart. Colours come from the theme tokens in shell.css.

import type { ResultChart, ResultTable } from "../api";

export function Provenance({ source, truth }: { source: string; truth: string }) {
  return (
    <dl className="an-prov small">
      <dt>Source</dt>
      <dd>{source}</dd>
      <dt>Checked against</dt>
      <dd>{truth}</dd>
    </dl>
  );
}

// A metric or threshold in 0 to 1 reads as a ratio against its own whole, so it gets a meter
// beside its number wherever a results table shows one; a count, a loss or an epoch number does
// not, and is left as plain text.
export const isRatio = (v: unknown): v is number => typeof v === "number" && v >= 0 && v <= 1;

export function Bar({ value, max, label }: { value: number; max: number; label: string }) {
  const w = max > 0 ? Math.max(value > 0 ? 2 : 0, (value / max) * 100) : 0;
  return (
    <span className="an-cellbar" aria-label={label}>
      <span className="an-cellbar-fill" style={{ width: `${w}%` }} />
    </span>
  );
}

export function Tile({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="an-tile">
      <span className="an-tile-label small">{label}</span>
      <span className="an-tile-value num">{value}</span>
      <span className="an-tile-sub small muted">{sub}</span>
    </div>
  );
}

export interface ChartPoint {
  x: number;
  y: number;
  lo: number | null;
  hi: number | null;
  marked: boolean;
}

/** The points of a table's chart; rows whose x or y is not a number are left out. */
export function chartPoints(t: ResultTable, c: ResultChart): ChartPoint[] {
  const xi = t.columns.indexOf(c.x);
  const yi = t.columns.indexOf(c.y);
  const ii = c.interval ? t.columns.indexOf(c.interval) : -1;
  const mi = c.mark ? t.columns.indexOf(c.mark) : -1;
  if (xi < 0 || yi < 0) return [];
  const out: ChartPoint[] = [];
  for (const row of t.rows) {
    const x = row[xi];
    const y = row[yi];
    if (typeof x !== "number" || typeof y !== "number") continue;
    const m = ii >= 0 ? /^\s*([\d.]+)\s+to\s+([\d.]+)\s*$/.exec(String(row[ii] ?? "")) : null;
    out.push({ x, y, lo: m ? Number(m[1]) : null, hi: m ? Number(m[2]) : null, marked: mi >= 0 && Boolean(row[mi]) });
  }
  return out;
}

// Rates from 0 to 1 on both axes, so the picture never exaggerates a small difference. A table
// declares this chart itself (its x and y columns), so the same plot renders wherever that table
// is shown: Results and Training both carry reports built from the same result files.
export function ResultPlot({ t, c }: { t: ResultTable; c: ResultChart }) {
  const pts = chartPoints(t, c);
  if (pts.length < 2) return null;
  const W = 360;
  const H = 220;
  const L = 44;
  const B = 34;
  const T = 10;
  const R = 12;
  const sx = (v: number) => L + v * (W - L - R);
  const sy = (v: number) => T + (1 - v) * (H - T - B);
  const line = [...pts].sort((a, b) => a.x - b.x || b.y - a.y);
  const chosen = pts.find((p) => p.marked);
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const label = `${c.y} against ${c.x}${chosen ? `; chosen point ${c.x.toLowerCase()} ${chosen.x}, ${c.y.toLowerCase()} ${chosen.y}` : ""}`;
  return (
    <figure className="res-plot">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        {ticks.map((v) => (
          <g key={v}>
            <line className="res-plot-grid" x1={sx(0)} x2={sx(1)} y1={sy(v)} y2={sy(v)} />
            <text className="res-plot-tick" x={L - 6} y={sy(v) + 4} textAnchor="end">
              {v}
            </text>
            <text className="res-plot-tick" x={sx(v)} y={H - B + 16} textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        <polyline className="res-plot-line" points={line.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")} />
        {pts.map((p, i) =>
          p.lo !== null && p.hi !== null ? <line key={`i${i}`} className="res-plot-interval" x1={sx(p.x)} x2={sx(p.x)} y1={sy(p.lo)} y2={sy(p.hi)} /> : null,
        )}
        {pts.map((p, i) => (
          <circle key={i} className={p.marked ? "res-plot-point marked" : "res-plot-point"} cx={sx(p.x)} cy={sy(p.y)} r={p.marked ? 5 : 3.5} />
        ))}
        <text className="res-plot-axis" x={(sx(0) + sx(1)) / 2} y={H - 4} textAnchor="middle">
          {c.x}
        </text>
        <text className="res-plot-axis" x={12} y={(sy(0) + sy(1)) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(sy(0) + sy(1)) / 2})`}>
          {c.y}
        </text>
      </svg>
      <figcaption className="muted small">
        Each point is one row of the table below{c.interval ? `; bars show the ${c.interval.toLowerCase()}` : ""}
        {chosen ? "; the larger point is the chosen one" : ""}.
      </figcaption>
    </figure>
  );
}
