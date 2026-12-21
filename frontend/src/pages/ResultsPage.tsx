import { Link } from "react-router-dom";
import { api, type ResultReport, type ResultTable } from "../api";
import { Bar, chartPoints, isRatio, ResultPlot } from "../components/charts";
import { AsyncBlock, Empty, PageHeader } from "../components/ui";
import { useAsync } from "../util";

// Re-exported for tests: the chart math lives in components/charts.tsx, shared with Training.
export { chartPoints };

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
                  {!t.chart && j !== gap && isRatio(v) ? (
                    <>
                      <Bar value={v} max={1} label={`${t.columns[j]}: ${value(v)}`} />{" "}
                    </>
                  ) : null}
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
        {r.module ? <span className={`module-chip module-chip-${r.module}`}>{MODULE_TITLES[r.module] ?? r.module}</span> : null}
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
                      <a href={`#${anchor(r.file)}`}>{r.title}</a>{" "}
                      {r.module ? <span className={`module-chip module-chip-${r.module}`}>{MODULE_TITLES[r.module] ?? r.module}</span> : null}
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
