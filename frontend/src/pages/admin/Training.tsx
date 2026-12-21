import { api, type ResultReport, type ResultTable, type TrainedModel } from "../../api";
import { AsyncBlock, Empty, PageHeader } from "../../components/ui";
import { Bar, isRatio, ResultPlot } from "../../components/charts";
import { fmtNumber, humanize, useAsync } from "../../util";

// Modules in the order the platform describes them; anything else is listed after.
const MODULES: { id: string; title: string; chip: string; sub: string }[] = [
  { id: "anomaly", title: "Module 1: anomaly detection", chip: "Module 1", sub: "Fall model and the cascade" },
  { id: "reid", title: "Module 2: re-identification", chip: "Module 2", sub: "Appearance models and identity across cameras and days" },
  { id: "search", title: "Module 3: person search", chip: "Module 3", sub: "Text to person retrieval" },
  { id: "orchestrator", title: "Agent and the whole chain", chip: "Agent", sub: "Tier 3 reasoning, evidence and replay" },
];

function moduleOf(key: string): string {
  return key.split("/")[0];
}

// Nested metrics become rows such as "home_rooms_video.recall"; lists (training histories) are skipped.
function flatten(obj: unknown, prefix = ""): [string, number | string][] {
  if (obj === null || obj === undefined) return [];
  if (typeof obj === "number" || typeof obj === "string" || typeof obj === "boolean") return [[prefix, typeof obj === "boolean" ? String(obj) : obj]];
  if (Array.isArray(obj)) return [];
  return Object.entries(obj as Record<string, unknown>).flatMap(([k, v]) => flatten(v, prefix ? `${prefix}.${k}` : k));
}

function cell(v: string | number | null | undefined): string {
  if (v === null || v === undefined) return "";
  return typeof v === "number" ? (Number.isInteger(v) ? String(v) : fmtNumber(v, 3)) : v;
}

function Table({ t }: { t: ResultTable }) {
  return (
    <div className="table-wrap">
      {t.title ? <h4 className="results-table-title">{t.title}</h4> : null}
      {t.chart ? <ResultPlot t={t} c={t.chart} /> : null}
      <table className="table">
        <thead>
          <tr>
            {t.columns.map((c, i) => (
              <th key={c} className={i > 0 ? "col-num" : undefined}>
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {t.rows.map((row, i) => (
            <tr key={i}>
              {row.map((v, j) => (
                <td key={j} className={j > 0 ? "col-num num" : undefined}>
                  {j > 0 && isRatio(v) ? (
                    <>
                      <Bar value={v} max={1} label={`${t.columns[j]}: ${cell(v)}`} />{" "}
                    </>
                  ) : null}
                  {cell(v)}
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
  return (
    <section className="panel">
      <div className="panel-title-row">
        <h3 className="panel-title">{r.title}</h3>
        {r.source ? <span className="muted small">Source: {r.source}</span> : null}
      </div>
      {r.description ? <p className="muted small">{r.description}</p> : null}
      {(r.tables ?? []).map((t, i) => (
        <Table key={i} t={t} />
      ))}
    </section>
  );
}

function ModelCard({ m }: { m: TrainedModel }) {
  const metrics = flatten(m.metrics);
  const calib = Object.entries(m.calibration);
  return (
    <section className={`panel model-card${m.production ? " row-prod" : ""}`}>
      <div className="panel-title-row">
        <h3 className="panel-title mono-title">
          {m.key} {m.version}
        </h3>
        <span className={`badge reg reg-${m.status ?? "staged"}`}>{humanize(m.status ?? "staged")}</span>
      </div>
      <p className="small">
        <strong>{m.name}</strong>
        {m.framework ? <span className="muted"> ({m.framework})</span> : null}
        {m.training.notebook ? <span className="muted">, notebook {m.training.notebook}</span> : null}
        {m.training.platform ? <span className="muted"> on {m.training.platform}</span> : null}
        {m.training.epochs ? <span className="muted">, {m.training.epochs} epochs</span> : null}
        {m.training.datasets.length ? <span className="muted">, data: {m.training.datasets.join(", ")}</span> : null}
        {m.note ? <span className="muted">, {m.note}</span> : null}
      </p>
      <div className="model-card-grid">
        <div>
          <h4 className="results-table-title">Metrics reported by training</h4>
          {metrics.length === 0 ? (
            <span className="muted small">This training run reported no metrics; its evaluation appears under Evaluation once a suite has run on it.</span>
          ) : (
            <table className="table compact">
              <tbody>
                {metrics.map(([k, v]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td className="col-num num">
                      {isRatio(v) ? (
                        <>
                          <Bar value={v} max={1} label={`${k}: ${cell(v)}`} />{" "}
                        </>
                      ) : null}
                      {cell(v)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
        <div>
          <h4 className="results-table-title">Calibration</h4>
          {calib.length === 0 ? (
            <span className="muted small">This bundle carries no calibration file, so its thresholds come from the site calibration or the module defaults.</span>
          ) : (
            <table className="table compact">
              <tbody>
                {calib.map(([k, v]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td className="col-num num">
                      {isRatio(v) ? (
                        <>
                          <Bar value={v} max={1} label={`${k}: ${cell(v)}`} />{" "}
                        </>
                      ) : null}
                      {cell(typeof v === "boolean" ? String(v) : v)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </section>
  );
}

export default function TrainingPage() {
  const state = useAsync(() => api.trainingResults(), []);
  return (
    <div className="page">
      <PageHeader
        title="Training results"
        sub="What each module's notebook measured when its model was trained, and result reports from the results folder. These numbers are recorded, not re-run here."
      />
      <AsyncBlock state={state} isEmpty={(d) => d.models.length === 0 && d.reports.length === 0} empty={<Empty title="No trained models or reports yet." />}>
        {(d) => {
          const ids = [...MODULES.map((m) => m.id), ...new Set([...d.models.map((m) => moduleOf(m.key)), ...d.reports.map((r) => r.module ?? "other")])];
          const seen = new Set<string>();
          return (
            <div className="training">
              {ids
                .filter((id) => !seen.has(id) && seen.add(id))
                .map((id) => {
                  const meta = MODULES.find((m) => m.id === id) ?? { id, title: humanize(id), sub: "" };
                  const reports = d.reports.filter((r) => (r.module ?? "other") === id);
                  const models = d.models.filter((m) => moduleOf(m.key) === id);
                  if (reports.length === 0 && models.length === 0) return null;
                  const chip = (meta as { chip?: string }).chip;
                  return (
                    <div key={id} className="training-module">
                      <div className="training-module-head">
                        {chip ? <span className={`module-chip module-chip-${id}`}>{chip}</span> : null}
                        <h2 className="training-module-title">{meta.title}</h2>
                      </div>
                      {meta.sub ? <p className="muted small">{meta.sub}</p> : null}
                      {reports.map((r) => (
                        <Report key={r.file} r={r} />
                      ))}
                      {models.map((m) => (
                        <ModelCard key={`${m.key}@${m.version}`} m={m} />
                      ))}
                    </div>
                  );
                })}
            </div>
          );
        }}
      </AsyncBlock>
    </div>
  );
}
