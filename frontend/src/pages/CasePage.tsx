import { Link, useParams } from "react-router-dom";
import { api, type Case } from "../api";
import { CaseView } from "../components/CaseView";
import { AsyncBlock, Empty, PageHeader } from "../components/ui";
import { useLiveTopic } from "../useLive";
import { useAsync } from "../util";

export default function CasePage() {
  const { id = "" } = useParams();
  const state = useAsync(() => api.caseDetail(id), [id]);

  // A case still under investigation updates in place as rounds complete.
  useLiveTopic<Case>("case", (c) => {
    if (c?.case_id === id) state.reload();
  });

  return (
    <div className="page">
      <PageHeader
        title={`Case ${id}`}
        sub={<Link to="/investigate/cases">All cases</Link>}
      />
      <AsyncBlock state={state} empty={<Empty title="This case was not found." />} isEmpty={(d) => !d || !d.case}>
        {(d) => <CaseView data={d.case} log={d.log ?? []} />}
      </AsyncBlock>
    </div>
  );
}
