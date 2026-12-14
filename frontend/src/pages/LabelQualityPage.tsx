import { api, type EngineTask } from "../api";
import { Bar } from "../components/charts";
import { Empty, ErrorNote, Loading, PageHeader } from "../components/ui";
import { fmtPct, humanize, useAsync } from "../util";

// Label, pipeline quality (/label/quality): how good the annotation pipeline is per label type
// (Phase A P4), from the measurements in results/annotation_engine.json. Proposer and judge
// accuracy are measured against public ground truth. Review columns that came from the simulated
// annotator are kept apart and marked, because they test the measurement path only and are never
// annotation results. Then each judge and whether it may auto accept, the findings of the
// refinement loop, and the state of the retraining loop. Site administrators and administrators.

const pct = (v: number | undefined | null, d = 1) => (v === undefined || v === null ? "" : fmtPct(v, d));

function simulatedNote(t: EngineTask): string | null {
  const s = t.simulated_review;
  if (!s) return null;
  return typeof s === "object" && s.note ? s.note : "Review columns come from a simulated annotator; they are not human annotation results.";
}

export default function LabelQualityPage() {
  const q = useAsync(() => api.labelQuality(), []);
  const e = q.data?.engine;
  const tasks = Object.entries(e?.tasks ?? {});
  const judges = Object.entries(e?.judges ?? {});
  const findings = Object.entries(e?.findings ?? {});
  return (
    <div className="page">
      <PageHeader
        title="Pipeline quality"
        sub="How well the proposers and judges label each type of item, measured against public ground truth, which judges may auto accept, and the retraining loop."
      />
      {q.error ? (
        <ErrorNote message={q.error} onRetry={q.reload} />
      ) : !q.data ? (
        <Loading />
      ) : !e ? (
        <Empty title="No measurements yet">{q.data.engine_note}</Empty>
      ) : (
        <>
          <section className="panel an-block" aria-labelledby="q-tasks">
            <h2 id="q-tasks">Per label type</h2>
            <p className="small muted">Measured against public ground truth. The proposer suggests a label; the judge checks it before a person sees it.</p>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th scope="col">Label type</th>
                    <th scope="col">Items with truth</th>
                    <th scope="col">Proposer accuracy</th>
                    <th scope="col">When it commits</th>
                    <th scope="col">Abstains</th>
                    <th scope="col">Judge accuracy</th>
                    <th scope="col">Judge false accepts</th>
                    <th scope="col">Auto accepted</th>
                  </tr>
                </thead>
                <tbody>
                  {tasks.map(([k, t]) => (
                    <tr key={k}>
                      <td>
                        {humanize(t.task || k)}
                        <div className="muted small">{t.dataset}</div>
                      </td>
                      <td className="num">{t.items_with_gold ?? ""}</td>
                      <td className="num">
                        {t.proposer_accuracy !== undefined ? <Bar value={t.proposer_accuracy} max={1} label={pct(t.proposer_accuracy)} /> : null} {pct(t.proposer_accuracy)}
                      </td>
                      <td className="num">{pct(t.proposer_accuracy_committed)}</td>
                      <td className="num">{pct(t.proposer_abstain_rate)}</td>
                      <td className="num">{pct(t.judge_accuracy)}</td>
                      <td className="num">{pct(t.judge_false_accept_rate)}</td>
                      <td className="num">
                        {t.auto_accepted ?? 0}
                        {t.auto_accepted_wrong ? <span className="an-trouble"> ({t.auto_accepted_wrong} wrong)</span> : null}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {tasks.map(([k, t]) => (
              <p key={k} className="small muted">
                {humanize(t.task || k)}: proposer {t.proposer}; judge {t.judge}.
              </p>
            ))}
          </section>

          {tasks.some(([, t]) => simulatedNote(t)) ? (
            <section className="panel an-block" aria-labelledby="q-sim">
              <h2 id="q-sim">Review columns (simulated)</h2>
              <p className="cls-synthetic small" role="note">
                <strong>Simulated.</strong> These come from a simulated annotator that tests the measurement path. They are not human annotation results and are
                never reported as such.
              </p>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th scope="col">Label type</th>
                      <th scope="col">Final accuracy against truth</th>
                      <th scope="col">Cohen's kappa</th>
                      <th scope="col">Median seconds per item</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tasks
                      .filter(([, t]) => simulatedNote(t))
                      .map(([k, t]) => (
                        <tr key={k}>
                          <td>{humanize(t.task || k)}</td>
                          <td className="num">{pct(t.final_gold_accuracy)}</td>
                          <td className="num">{t.final_kappa?.toFixed(2) ?? ""}</td>
                          <td className="num">{t.median_seconds ?? ""}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </section>
          ) : null}

          <section className="panel an-block" aria-labelledby="q-judges">
            <h2 id="q-judges">Judges and auto accept</h2>
            {judges.length === 0 ? (
              <p className="muted">No judge has been measured yet.</p>
            ) : (
              judges.map(([k, j]) => (
                <div key={k} className="q-judge">
                  <h3>
                    {humanize(j.task || k)}{" "}
                    <span className={j.auto_accept_allowed ? "rel-tag" : "rel-tag working"}>{j.auto_accept_allowed ? "May auto accept" : "Every item goes to a person"}</span>
                  </h3>
                  <p className="small">
                    {j.items} items on {j.dataset}: agreement {pct(j.agreement)}, false accepts {pct(j.false_accept_rate)} (limit {pct(j.threshold, 0)}), false rejects{" "}
                    {pct(j.false_reject_rate)}. {j.reason ? `${j.reason}.` : ""}
                  </p>
                  {j.by_confidence?.length ? (
                    <div className="table-wrap">
                      <table className="table">
                        <caption className="small muted">By the proposer's confidence</caption>
                        <thead>
                          <tr>
                            <th scope="col">Confidence</th>
                            <th scope="col">Items</th>
                            <th scope="col">Agreement</th>
                            <th scope="col">False accepts</th>
                            <th scope="col">False rejects</th>
                          </tr>
                        </thead>
                        <tbody>
                          {j.by_confidence.map((b) => (
                            <tr key={b.confidence}>
                              <td className="num">{b.confidence}</td>
                              <td className="num">{b.items}</td>
                              <td className="num">{pct(b.agreement)}</td>
                              <td className="num">{pct(b.false_accept_rate)}</td>
                              <td className="num">{pct(b.false_reject_rate)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : null}
                  {j.note ? <p className="small muted">{j.note}</p> : null}
                </div>
              ))
            )}
          </section>

          {findings.length ? (
            <section className="panel an-block" aria-labelledby="q-find">
              <h2 id="q-find">Findings of the refinement loop</h2>
              {findings.map(([k, f]) => (
                <div key={k}>
                  <h3>{humanize(k)}</h3>
                  {f.diagnosis ? <p className="small">{f.diagnosis}</p> : null}
                  {f.note ? <p className="small muted">{f.note}</p> : null}
                </div>
              ))}
            </section>
          ) : null}

          <section className="panel an-block" aria-labelledby="q-loop">
            <h2 id="q-loop">Retraining loop</h2>
            {q.data.retraining.length ? (
              <pre className="small">{JSON.stringify(q.data.retraining, null, 2)}</pre>
            ) : (
              <p className="muted">{q.data.retraining_note}</p>
            )}
          </section>
          <p className="small muted">
            Source: <code>{q.data.file}</code>. {e.description}
          </p>
        </>
      )}
    </div>
  );
}
