import { useState } from "react";
import { Link } from "react-router-dom";
import { api, type Case } from "../api";
import { CaseView } from "../components/CaseView";
import { ErrorNote, Loading, PageHeader, SearchTabs } from "../components/ui";
import { fmtTime } from "../util";

const EXAMPLES = [
  "Where did person P3 go after camera 1?",
  "Who left the bag on camera 2?",
  "Find a person in a red shirt with dark trousers on day 2",
  "Was anyone on the library stairs after 18:00?",
];

interface Asked {
  question: string;
  at: number;
  result?: Case;
  error?: string;
}

export default function AskPage() {
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState<Asked[]>([]);
  const [pending, setPending] = useState(false);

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
      <SearchTabs />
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
        {EXAMPLES.map((q) => (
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
                <Link to={`/cases/${encodeURIComponent(current.result.case_id)}`}>case {current.result.case_id}</Link>.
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
                {h.result ? <Link to={`/cases/${encodeURIComponent(h.result.case_id)}`}>{h.question}</Link> : <span>{h.question}</span>}
                {h.error ? <span className="form-error small">Failed</span> : null}
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  );
}
