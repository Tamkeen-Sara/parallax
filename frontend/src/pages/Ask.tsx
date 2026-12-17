import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Case } from "../api";
import { CaseView } from "../components/CaseView";
import { useSite } from "../cameras";
import { ErrorNote, Loading, PageHeader } from "../components/ui";
import { fmtTime } from "../util";

// Generic examples only: a camera or room named here must exist on every site this page can
// serve, so nothing invites a question about a room the current site has no camera in.
const GENERIC_EXAMPLES = [
  "Where did person P3 go after camera 1?",
  "Who left the bag on camera 2?",
  "Find a person in a red shirt with dark trousers on day 2",
];

interface Asked {
  question: string;
  at: number;
  result?: Case;
  error?: string;
}

export default function AskPage() {
  const { cameras } = useSite();
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState<Asked[]>([]);
  const [pending, setPending] = useState(false);

  // One example built from this site's own cameras, so it never names a room the site has none of.
  const examples = useMemo(() => {
    const corridor = (cameras.data ?? []).find((c) => /corridor|stair|gate|entrance/i.test(c.location || c.name));
    const siteExample = corridor ? `Was anyone on ${corridor.name} after 18:00?` : null;
    return siteExample ? [...GENERIC_EXAMPLES, siteExample] : GENERIC_EXAMPLES;
  }, [cameras.data]);

  const ask = async (q: string) => {
    const text = q.trim();
    if (!text || pending) return;
    setPending(true);
    setQuestion(text);
    const entry: Asked = { question: text, at: Date.now() / 1000 };
    setHistory((h) => [entry, ...h]);
    try {
      const result = await api.ask(text);
      setHistory((h) => h.map((x) => (x === entry ? { ...x, result } : x)));
    } catch (e) {
      setHistory((h) => h.map((x) => (x === entry ? { ...x, error: e instanceof Error ? e.message : String(e) } : x)));
    } finally {
      setPending(false);
    }
  };

  const current = history[0];

  return (
    <div className="page">
      <PageHeader title="Ask" sub="Ask the agent a question about the footage. It answers only with what it can cite from tracks, events and stored frames." />
      <form
        className="ask-form"
        onSubmit={(e) => {
          e.preventDefault();
          ask(question);
        }}
      >
        <label htmlFor="ask-input" className="visually-hidden">
          Question
        </label>
        <input
          id="ask-input"
          className="ask-input"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Where did person P3 go after leaving camera 1?"
          autoComplete="off"
        />
        <button type="submit" className="btn btn-primary" disabled={pending || !question.trim()}>
          {pending ? "Investigating" : "Ask"}
        </button>
      </form>
      <div className="chips examples" aria-label="Example questions">
        {examples.map((q) => (
          <button key={q} type="button" className="chip-btn" onClick={() => ask(q)} disabled={pending}>
            {q}
          </button>
        ))}
      </div>

      {current ? (
        <section className="ask-result">
          {current.result ? (
            <>
              <p className="muted small">
                Answer to your question at {fmtTime(current.at)}. Saved as{" "}
                <Link to={`/investigate/cases/${encodeURIComponent(current.result.case_id)}`}>case {current.result.case_id}</Link>.
              </p>
              <CaseView data={current.result} />
            </>
          ) : current.error ? (
            <ErrorNote message={current.error} onRetry={() => ask(current.question)} />
          ) : (
            <Loading label="The agent is gathering evidence. This usually takes a few seconds." />
          )}
        </section>
      ) : null}

      {history.length > 1 ? (
        <section className="panel ask-history">
          <h2 className="panel-title">Earlier questions in this session</h2>
          <ul>
            {history.slice(1).map((h, i) => (
              <li key={i}>
                <span className="num muted">{fmtTime(h.at)}</span>
                {h.result ? <Link to={`/investigate/cases/${encodeURIComponent(h.result.case_id)}`}>{h.question}</Link> : <span>{h.question}</span>}
                {h.error ? <span className="form-error small">Failed</span> : null}
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  );
}
