import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Case, type Verdict } from "../api";
import { AsyncBlock, Empty, ErrorNote, Loading, PageHeader, VerdictBadge } from "../components/ui";
import { useSite } from "../cameras";
import { CameraFilterNote } from "../components/CameraFilterNote";
import { useLiveTopic } from "../useLive";
import { fmtDateTime, fmtUsd, humanize, useAsync } from "../util";

const FILTERS: (Verdict | "all" | "open")[] = ["all", "abnormal", "insufficient", "unknown_kind", "normal", "answer", "open"];

export default function CasesPage() {
  const state = useAsync(() => api.cases(200), []);
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>("all");
  const { cameraFilter } = useSite();
  // A case has no camera of its own; it belongs to the camera of the event it investigates.
  // With a camera chosen, the events of that camera decide which cases stay. Operator
  // questions are not tied to one camera, so they show only under all cameras.
  const camEvents = useAsync(
    () => (cameraFilter ? api.events({ camera_id: cameraFilter, limit: 1000 }).then((evs) => new Set(evs.map((e) => e.event_id))) : Promise.resolve(null)),
    [cameraFilter],
  );
  const onCamera = (c: Case) => !cameraFilter || (!!c.event_id && !!camEvents.data?.has(c.event_id));

  useLiveTopic<Case>("case", (c) =>
    state.setData((prev) => {
      if (!prev || !c?.case_id) return prev;
      const rest = prev.filter((x) => x.case_id !== c.case_id);
      return [c, ...rest].sort((a, b) => b.opened_at - a.opened_at);
    }),
  );

  const counts = useMemo(() => {
    const ids = camEvents.data;
    const mine = (state.data ?? []).filter((c) => !cameraFilter || (!!c.event_id && !!ids?.has(c.event_id)));
    const m: Record<string, number> = { all: mine.length, open: 0 };
    for (const c of mine) {
      const k = c.verdict ?? "open";
      m[k] = (m[k] ?? 0) + 1;
    }
    return m;
  }, [state.data, cameraFilter, camEvents.data]);

  return (
    <div className="page">
      <PageHeader title="Cases" sub="Every event the agent investigated and every question an operator asked, with the verdict and its evidence." />
      <CameraFilterNote>Operator questions are not tied to one camera, so they are hidden.</CameraFilterNote>
      <div className="seg seg-wrap" role="group" aria-label="Filter by verdict">
        {FILTERS.map((f) => (
          <button key={f} type="button" aria-pressed={filter === f} onClick={() => setFilter(f)}>
            {f === "all" ? "All" : f === "open" ? "Open" : humanize(f)} <span className="num muted">{counts[f] ?? 0}</span>
          </button>
        ))}
      </div>
      <AsyncBlock state={state} empty={<Empty title="No cases yet.">Cases open when the agent escalates an event, or when you ask a question on the Ask screen.</Empty>}>
        {(cases) => {
          if (cameraFilter && camEvents.error) return <ErrorNote message={camEvents.error} onRetry={camEvents.reload} />;
          if (cameraFilter && (camEvents.loading || !camEvents.data)) return <Loading label="Finding this camera's cases" />;
          const list = cases.filter((c) => onCamera(c) && (filter === "all" || (c.verdict ?? "open") === filter));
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
                        <Link to={`/investigate/cases/${encodeURIComponent(c.case_id)}`} className="row-title">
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
