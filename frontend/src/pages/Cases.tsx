import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Case, type Verdict } from "../api";
import { AsyncBlock, Empty, PageHeader, VerdictBadge } from "../components/ui";
import { useLiveTopic } from "../useLive";
import { fmtDateTime, fmtUsd, humanize, useAsync } from "../util";

const FILTERS: (Verdict | "all" | "open")[] = ["all", "abnormal", "insufficient", "unknown_kind", "normal", "answer", "open"];

export default function CasesPage() {
  const state = useAsync(() => api.cases(200), []);
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>("all");

  useLiveTopic<Case>("case", (c) =>
    state.setData((prev) => {
      if (!prev || !c?.case_id) return prev;
      const rest = prev.filter((x) => x.case_id !== c.case_id);
      return [c, ...rest].sort((a, b) => b.opened_at - a.opened_at);
    }),
  );

  const counts = useMemo(() => {
    const m: Record<string, number> = { all: state.data?.length ?? 0, open: 0 };
    for (const c of state.data ?? []) {
      const k = c.verdict ?? "open";
      m[k] = (m[k] ?? 0) + 1;
    }
    return m;
  }, [state.data]);

  return (
    <div className="page">
      <PageHeader title="Cases" sub="Every event the agent investigated and every question an operator asked, with the verdict and its evidence." />
      <div className="seg seg-wrap" role="group" aria-label="Filter by verdict">
        {FILTERS.map((f) => (
          <button key={f} type="button" aria-pressed={filter === f} onClick={() => setFilter(f)}>
            {f === "all" ? "All" : f === "open" ? "Open" : humanize(f)} <span className="num muted">{counts[f] ?? 0}</span>
          </button>
        ))}
      </div>
      <AsyncBlock state={state} empty={<Empty title="No cases yet.">Cases open when the agent escalates an event, or when you ask a question on the Ask screen.</Empty>}>
        {(cases) => {
          const list = cases.filter((c) => filter === "all" || (c.verdict ?? "open") === filter);
          if (list.length === 0) return <Empty title="No cases match this filter." />;
          return (
            <div className="table-wrap">
              <table className="table cases-table">
                <thead>
                  <tr>
                    <th>Verdict</th>
                    <th>Case</th>
                    <th>Origin</th>
                    <th>Opened</th>
                    <th className="col-num">Claims</th>
                    <th className="col-num">Rounds</th>
                    <th className="col-num">Cost</th>
                  </tr>
                </thead>
                <tbody>
                  {list.map((c) => (
                    <tr key={c.case_id} className="row-link">
                      <td>
                        <VerdictBadge verdict={c.verdict} severity={c.severity} />
                      </td>
                      <td>
                        <Link to={`/cases/${encodeURIComponent(c.case_id)}`} className="row-title">
                          {c.question ?? (c.explanation[0] ? String(c.explanation[0].text ?? "") : c.case_id)}
                        </Link>
                        <span className="row-sub">{c.case_id}</span>
                      </td>
                      <td className="nowrap">{c.origin === "question" ? "Operator question" : c.event_id ? `Event ${c.event_id}` : humanize(c.origin)}</td>
                      <td className="num nowrap">{fmtDateTime(c.opened_at)}</td>
                      <td className="col-num num">{c.claims.length}</td>
                      <td className="col-num num">{c.rounds}</td>
                      <td className="col-num num">{fmtUsd(c.cost_usd)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }}
      </AsyncBlock>
    </div>
  );
}
