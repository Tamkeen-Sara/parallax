import { Link } from "react-router-dom";
import { api, type ResultChart, type ResultReport, type ResultTable } from "../api";
import { AsyncBlock, Empty, PageHeader } from "../components/ui";
import { useAsync } from "../util";

// Admin, results (/admin/results): every results table the project has recorded, read from the
// results folder through the API. The component table comes first, with each reproduction beside
// the paper's number and the gap between them. Numbers are shown exactly as recorded, never
// rounded, and each table names the runs that produced it. Nothing is re-run on this page.

const COMPONENTS = "components.json";
// Reports that have a screen of their own, shown there in full.
const OWN_SCREEN: Record<string, { path: string; label: string }> = {
  "annotation_engine.json": { path: "/label/quality", label: "Pipeline quality" },
};
const MODULE_TITLES: Record<string, string> = {
  anomaly: "Module 1",
  reid: "Module 2",
  search: "Module 3",
  orchestrator: "Agent",
};

const anchor = (file: string) => `res-${file.replace(/\W+/g, "-")}`;

function value(v: string | number | null | undefined): string {
  if (v === null || v === undefined || v === "") return "";
  return String(v);
}

interface ChartPoint {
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

// Rates from 0 to 1 on both axes, so the picture never exaggerates a small difference.
function ResultPlot({ t, c }: { t: ResultTable; c: ResultChart }) {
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

function ResultGrid({ t }: { t: ResultTable }) {
  const gap = t.columns.indexOf("Gap");
  return (
    <div className="table-wrap">
      {t.title ? <h3 className="results-table-title">{t.title}</h3> : null}
      {t.chart ? <ResultPlot t={t} c={t.chart} /> : null}
      <table className="table res-table">
        <thead>
          <tr>
            {t.columns.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {t.rows.map((row, i) => (
            <tr key={i}>
              {row.map((v, j) => (
                <td
                  key={j}
                  className={[typeof v === "number" ? "num" : "", j === gap && typeof v === "number" ? (v < 0 ? "res-gap-below" : "res-gap-above") : ""].join(" ").trim() || undefined}
                >
                  {j === gap && typeof v === "number" && v > 0 ? `+${v}` : value(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Report({ r }: { r: ResultReport }) {
  const own = OWN_SCREEN[r.file];
  return (
    <section className="panel res-report" id={anchor(r.file)} aria-labelledby={`${anchor(r.file)}-title`}>
      <div className="panel-title-row">
        <h2 className="panel-title" id={`${anchor(r.file)}-title`}>
          {r.title}
        </h2>
        <span className="muted small mono">{r.file}</span>
      </div>
      {r.description ? <p className="small res-description">{r.description}</p> : null}
      {r.source ? <p className="muted small">Source: {r.source}</p> : null}
      {(r.tables ?? []).map((t, i) => (
        <ResultGrid key={i} t={t} />
      ))}
      {own && !(r.tables ?? []).length ? (
        <p className="small">
          This report is shown in full on <Link to={own.path}>{own.label}</Link>.
        </p>
      ) : null}
      {r.notes?.length ? (
        <ul className="res-notes" aria-label="Limits of these numbers">
          {r.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}

export default function ResultsPage() {
  const state = useAsync(() => api.trainingResults(), []);
  return (
    <div className="page">
      <PageHeader
        title="Results"
        sub="Every recorded results table: component reproductions beside the paper's number, then the module and agent tables. Each names the runs behind it; nothing is re-run here."
      />
      <AsyncBlock state={state} isEmpty={(d) => d.reports.length === 0} empty={<Empty title="No results recorded yet." />}>
        {(d) => {
          const reports = [...d.reports].sort(
            (a, b) =>
              Number(b.file === COMPONENTS) - Number(a.file === COMPONENTS) ||
              (a.module ?? "zz").localeCompare(b.module ?? "zz") ||
              a.file.localeCompare(b.file),
          );
          return (
            <>
              <nav className="panel res-contents" aria-label="Results tables">
                <ol>
                  {reports.map((r) => (
                    <li key={r.file}>
                      <a href={`#${anchor(r.file)}`}>{r.title}</a>
                      {r.module ? <span className="muted small"> ({MODULE_TITLES[r.module] ?? r.module})</span> : null}
                    </li>
                  ))}
                </ol>
              </nav>
              {reports.map((r) => (
                <Report key={r.file} r={r} />
              ))}
            </>
          );
        }}
      </AsyncBlock>
    </div>
  );
}
