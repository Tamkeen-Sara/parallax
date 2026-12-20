import { useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, sentenceCites, sentenceText, type Case, type Claim, type LogRecord, type ReplayResult, type Sighting, type Verdict } from "../api";
import { fmtDateTime, fmtDuration, fmtPct, fmtShortTime, fmtUsd, humanize } from "../util";
import { useSession } from "../session";
import { ClaimStatusBadge, ClipButton, ClipPlayer, Empty, Lightbox, Thumb, VerdictBadge } from "./ui";

// A claim's structured detail, when its tool attached one (so far: the sightings behind a
// trajectory claim), read defensively since it travelled through a free-form JSON field.
function sightingsOf(c: Claim): Sighting[] | null {
  const s = c.detail?.sightings;
  if (!Array.isArray(s) || s.length === 0) return null;
  const rows = s.filter((r): r is Sighting => !!r && typeof r === "object" && typeof (r as Sighting).camera_id === "string" && typeof (r as Sighting).start_ts === "number");
  return rows.length ? rows : null;
}

const TIMELINE_SHOWN = 20;

// A prose sentence that lists ten sightings in one run-on line is hard to scan; this timeline
// replaces that with a row of labelled stops, one per sighting, in time order.
function SightingTimeline({ claim }: { claim: Claim }) {
  const sightings = sightingsOf(claim);
  if (!sightings) return null;
  const shown = sightings.slice(0, TIMELINE_SHOWN);
  const hidden = sightings.length - shown.length;
  return (
    <div className="sighting-timeline-wrap">
      <ol className="sighting-timeline" aria-label="Sightings in time order">
        {shown.map((s, i) => (
          <li key={`${s.tracklet_id}-${i}`}>
            <span className="st-dot" aria-hidden="true" />
            <span className="st-camera">{s.camera_id}</span>
            <span className="st-time muted">{fmtShortTime(s.start_ts)}</span>
          </li>
        ))}
      </ol>
      {hidden > 0 ? <p className="muted small">+{hidden} more, oldest to newest.</p> : null}
    </div>
  );
}

// The clip for a claim: the event it rests on if there is one, otherwise its first sighting.
function clipRef(refs: string[]): string | undefined {
  return refs.find((r) => r.startsWith("events/")) ?? refs[0];
}

// A claim about where someone went is a path across cameras, so it opens the replay of that path
// instead of the clip of one sighting.
function trajectoryOf(c: Claim): string | null {
  const m = /^trajectory:(.+)$/.exec(c.topic ?? "");
  return m ? m[1] : null;
}

const VERDICTS: Verdict[] = ["normal", "abnormal", "insufficient", "unknown_kind", "answer"];

function citationLabels(claims: Claim[]): Map<string, string> {
  const m = new Map<string, string>();
  claims.forEach((c, i) => m.set(c.claim_id, /^C\d+$/i.test(c.claim_id) ? c.claim_id.toUpperCase() : `C${i + 1}`));
  return m;
}

export function CaseView({ data, log }: { data: Case; log?: LogRecord[] }) {
  const labels = useMemo(() => citationLabels(data.claims), [data.claims]);
  const [active, setActive] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<{ ref: string; caption: string } | null>(null);
  const [clip, setClip] = useState<{ ref: string; caption: string } | null>(null);
  const rowRefs = useRef(new Map<string, HTMLTableRowElement>());
  const lit = hover ?? active;

  const focusClaim = (id: string) => {
    setActive((cur) => (cur === id ? null : id));
    const row = rowRefs.current.get(id);
    if (row) row.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  // Sentences that cite the lit claim are highlighted too, so the link reads both ways.
  const citedBy = (id: string | null) =>
    id ? new Set(data.explanation.map((s, i) => (sentenceCites(s).includes(id) ? i : -1)).filter((i) => i >= 0)) : new Set<number>();
  const litSentences = citedBy(lit);

  const duration = data.closed_at ? data.closed_at - data.opened_at : null;

  // Claims the explanation cites come first; the rest is background the agent looked up. With no
  // explanation (the agent abstained or ran out of time) every claim is shown as background.
  const cited = new Set(data.explanation.flatMap((s) => sentenceCites(s)));
  const main = data.claims.filter((c) => cited.has(c.claim_id));
  const context = data.claims.filter((c) => !cited.has(c.claim_id));

  return (
    <article className="case">
      <section className="case-verdict">
        <div className="case-verdict-main">
          <VerdictBadge verdict={data.verdict} severity={data.severity} large />
          {data.question ? (
            <p className="case-question">{data.question}</p>
          ) : data.event_id ? (
            <p className="case-question">
              Raised by event <Link to={`/investigate/events/${encodeURIComponent(data.event_id)}`}>{data.event_id}</Link>
            </p>
          ) : null}
        </div>
        <dl className="case-facts">
          <div>
            <dt>Opened</dt>
            <dd>{fmtDateTime(data.opened_at)}</dd>
          </div>
          <div>
            <dt>Closed</dt>
            <dd>{data.closed_at ? fmtDateTime(data.closed_at) : "Still open"}</dd>
          </div>
          {duration !== null ? (
            <div>
              <dt>Took</dt>
              <dd>{fmtDuration(duration)}</dd>
            </div>
          ) : null}
          <div>
            <dt>Rounds</dt>
            <dd className="num">{data.rounds}</dd>
          </div>
          <div>
            <dt>Model</dt>
            <dd>{data.model || "Not recorded"}</dd>
          </div>
          <div>
            <dt>Cost</dt>
            <dd className="num">{fmtUsd(data.cost_usd)}</dd>
          </div>
        </dl>
      </section>

      <section className="panel">
        <h2 className="panel-title">Explanation</h2>
        {data.explanation.length === 0 ? (
          <Empty title="No explanation was written for this case.">The agent may still be working, or it abstained without a narrative.</Empty>
        ) : (
          <ol className="explanation">
            {data.explanation.map((s, i) => {
              const cites = sentenceCites(s);
              return (
                <li key={i} className={litSentences.has(i) ? "lit" : undefined}>
                  <span className="sentence">{sentenceText(s)}</span>
                  {cites.map((cid) => (
                    <button
                      key={cid}
                      type="button"
                      className={`cite${active === cid ? " active" : ""}${labels.has(cid) ? "" : " missing"}`}
                      onClick={() => focusClaim(cid)}
                      onMouseEnter={() => setHover(cid)}
                      onMouseLeave={() => setHover(null)}
                      onFocus={() => setHover(cid)}
                      onBlur={() => setHover(null)}
                      aria-pressed={active === cid}
                      title={labels.has(cid) ? `Show claim ${labels.get(cid)} on the evidence board` : `Claim ${cid} is not on the evidence board`}
                    >
                      {labels.get(cid) ?? cid}
                    </button>
                  ))}
                </li>
              );
            })}
          </ol>
        )}
        {data.guardrail_notes.length > 0 ? (
          <div className="guardrails">
            <h3>Guardrail notes</h3>
            <ul>
              {data.guardrail_notes.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          </div>
        ) : null}
      </section>

      <section className="panel">
        <div className="panel-title-row">
          <h2 className="panel-title">Evidence board</h2>
          <span className="muted small">
            {data.claims.length} {data.claims.length === 1 ? "claim" : "claims"}, {data.claims.filter((c) => c.status === "verified").length} verified
          </span>
        </div>
        {data.claims.length === 0 ? (
          <Empty title="No claims were recorded." />
        ) : (
          <>
            {context.length > 0 && main.length > 0 ? (
              <p className="muted small">Claims the explanation cites. Background the agent looked up but did not use is listed below.</p>
            ) : null}
            {main.length > 0 ? claimTable(main) : null}
            {context.length > 0 ? (
              <details className="claim-context" open={main.length === 0}>
                <summary>
                  Background gathered by the agent ({context.length}) {main.length === 0 ? "" : ", not used in the explanation"}
                </summary>
                {claimTable(context)}
              </details>
            ) : null}
          </>
        )}
      </section>

      <CaseActions data={data} />

      {log ? <CaseLog records={log} head={data.log_head} /> : null}

      {lightbox ? <Lightbox refId={lightbox.ref} caption={lightbox.caption} onClose={() => setLightbox(null)} /> : null}
      {clip ? <ClipPlayer subject={{ ref: clip.ref }} caption={clip.caption} onClose={() => setClip(null)} /> : null}
    </article>
  );

  // A plain function, not a component, so rows are not remounted when the highlight changes.
  function claimTable(claims: Claim[]) {
    return (
          <div className="table-wrap">
            <table className="table board">
              <thead>
                <tr>
                  <th className="col-cite" title="Claim number; the explanation cites claims by this number">Claim</th>
                  <th>Statement</th>
                  <th>Source</th>
                  <th className="col-num">Confidence</th>
                  <th>Status</th>
                  <th>Evidence</th>
                </tr>
              </thead>
              <tbody>
                {claims.map((c) => (
                  <tr
                    key={c.claim_id}
                    ref={(el) => {
                      if (el) rowRefs.current.set(c.claim_id, el);
                      else rowRefs.current.delete(c.claim_id);
                    }}
                    className={`${lit === c.claim_id ? "lit" : ""} st-row-${c.status}`}
                    onClick={() => setActive((cur) => (cur === c.claim_id ? null : c.claim_id))}
                  >
                    <td className="col-cite">
                      <span className="cite static">{labels.get(c.claim_id)}</span>
                    </td>
                    <td>
                      <span className="claim-text">{c.text}</span>
                      {c.supports.length > 0 ? (
                        <span className="claim-supports">Agrees with {c.supports.map((s) => labels.get(s) ?? s).join(", ")}</span>
                      ) : null}
                      <SightingTimeline claim={c} />
                    </td>
                    <td>
                      <span className="source">{c.source}</span>
                      {c.direct_data ? <span className="direct" title="Read directly from the store">Direct data</span> : null}
                    </td>
                    <td className="col-num">
                      <span className="conf">
                        <span className="conf-bar" style={{ width: `${Math.round(Math.max(0, Math.min(1, c.confidence)) * 100)}%` }} />
                      </span>
                      <span className="num">{fmtPct(c.confidence)}</span>
                    </td>
                    <td>
                      <ClaimStatusBadge status={c.status} />
                    </td>
                    <td>
                      <div className="evidence-cell">
                        <div className="thumb-row">
                          {c.evidence_refs.length === 0 ? <span className="muted small">No frame backs this claim, so it cannot count as verified</span> : null}
                          {c.evidence_refs.slice(0, 4).map((r) => (
                            <Thumb key={r} refId={r} alt={`Evidence for ${labels.get(c.claim_id)}`} className="thumb-sm" onClick={() => setLightbox({ ref: r, caption: `${labels.get(c.claim_id)}: ${c.text}` })} />
                          ))}
                          {c.evidence_refs.length > 4 ? <span className="muted small">+{c.evidence_refs.length - 4}</span> : null}
                        </div>
                        {trajectoryOf(c) ? (
                          <Link className="btn btn-small" to={`/investigate/people/${encodeURIComponent(trajectoryOf(c) as string)}/replay`} onClick={(e) => e.stopPropagation()}>
                            Replay the path of {trajectoryOf(c)}
                          </Link>
                        ) : clipRef(c.evidence_refs) ? (
                          <span onClick={(e) => e.stopPropagation()}>
                            <ClipButton onClick={() => setClip({ ref: clipRef(c.evidence_refs) as string, caption: `${labels.get(c.claim_id)}: ${c.text}` })} />
                          </span>
                        ) : null}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
    );
  }
}

function CaseActions({ data }: { data: Case }) {
  // A viewer may replay a case to check it, but correcting a verdict is a change.
  const { canAct } = useSession();
  const [replay, setReplay] = useState<ReplayResult | null>(null);
  const [replayErr, setReplayErr] = useState<string | null>(null);
  const [replaying, setReplaying] = useState(false);
  const [verdict, setVerdict] = useState<Verdict>(data.verdict === "abnormal" ? "normal" : "abnormal");
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState<string | null>(null);
  const [saveErr, setSaveErr] = useState<string | null>(null);

  const runReplay = async () => {
    setReplaying(true);
    setReplayErr(null);
    try {
      setReplay(await api.replay(data.case_id));
    } catch (e) {
      setReplayErr(e instanceof Error ? e.message : String(e));
    } finally {
      setReplaying(false);
    }
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setSaveErr(null);
    setSaved(null);
    try {
      const c = await api.correct(data.case_id, verdict, note.trim());
      const id = c?.correction_id ? ` ${c.correction_id}` : "";
      setSaved(`Correction${id} saved. The verdict is now recorded as ${humanize(verdict).toLowerCase()}.`);
      setNote("");
    } catch (err) {
      setSaveErr(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const match = replay ? replay.ok && replay.original_verdict === replay.replayed_verdict : false;

  return (
    <section className="case-actions">
      <div className="panel">
        <h2 className="panel-title">Replay from log</h2>
        <p className="muted small">Rebuilds the verdict from the recorded prompts, responses and tool calls, without calling the model again.</p>
        <button type="button" className="btn" onClick={runReplay} disabled={replaying}>
          {replaying ? "Replaying" : "Replay from log"}
        </button>
        {replayErr ? <p className="form-error">{replayErr}</p> : null}
        {replay ? (
          <div className={`replay-result ${match ? "ok" : "bad"}`} role="status">
            <strong>{match ? "Replay matches the original verdict." : "Replay does not match the original verdict."}</strong>
            <span>
              Original {humanize(replay.original_verdict ?? "none")}, replayed {humanize(replay.replayed_verdict ?? "none")}, {replay.records_checked} records checked.
            </span>
          </div>
        ) : null}
      </div>
      {canAct ? (
      <form className="panel correction" onSubmit={submit}>
        <h2 className="panel-title">Correct this verdict</h2>
        <label className="field">
          <span>Verdict</span>
          <select value={verdict} onChange={(e) => setVerdict(e.target.value as Verdict)}>
            {VERDICTS.map((v) => (
              <option key={v} value={v}>
                {humanize(v)}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Note for the record</span>
          <textarea value={note} onChange={(e) => setNote(e.target.value)} rows={2} placeholder="What the agent got wrong, in one or two sentences." />
        </label>
        <button type="submit" className="btn btn-primary" disabled={saving || verdict === data.verdict}>
          {saving ? "Saving correction" : "Save correction"}
        </button>
        {verdict === data.verdict ? <p className="muted small">Choose a verdict different from the current one.</p> : null}
        {saveErr ? <p className="form-error">{saveErr}</p> : null}
        {saved ? <p className="form-ok">{saved}</p> : null}
      </form>
      ) : (
        <p className="muted small">Your role on this site is to view; an operator can correct this verdict.</p>
      )}
    </section>
  );
}

function payloadSummary(p: Record<string, unknown>): string {
  const parts: string[] = [];
  for (const [k, v] of Object.entries(p ?? {})) {
    let s: string;
    if (typeof v === "string") s = v;
    else if (typeof v === "number" || typeof v === "boolean") s = String(v);
    else if (v && typeof v === "object") {
      const j = JSON.stringify(v);
      s = j.length <= 48 ? j : Array.isArray(v) ? `[${v.length} items]` : `{${Object.keys(v).length} keys}`;
    }
    else s = "null";
    parts.push(`${k}=${s.length > 60 ? `${s.slice(0, 57)}...` : s}`);
    if (parts.length >= 4) break;
  }
  return parts.join("  ");
}

function CaseLog({ records, head }: { records: LogRecord[]; head: string | null }) {
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState<number | null>(null);
  const headOk = head ? records.some((r) => r.hash === head) : null;
  return (
    <section className="panel">
      <button type="button" className="disclosure" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        <span className="disclosure-caret" aria-hidden="true" />
        <span className="panel-title">Log records</span>
        <span className="muted small">
          {records.length} records in the hash chain
          {headOk === true ? ", case head found" : headOk === false ? ", case head not among these records" : ""}
        </span>
      </button>
      {open ? (
        records.length === 0 ? (
          <Empty title="No log records were returned for this case." />
        ) : (
          <ol className="log">
            {records.map((r) => (
              <li key={r.seq} className={r.hash === head ? "head" : undefined}>
                <button type="button" className="log-row" onClick={() => setExpanded((e) => (e === r.seq ? null : r.seq))} aria-expanded={expanded === r.seq}>
                  <span className="log-seq">{r.seq}</span>
                  <span className="log-time">{fmtDateTime(r.ts)}</span>
                  <span className="log-kind">{r.kind}</span>
                  <span className="log-actor">{r.actor}</span>
                  <span className="log-payload">{payloadSummary(r.payload)}</span>
                  <span className="log-hash" title={r.hash}>
                    {r.hash.slice(0, 10)}
                  </span>
                </button>
                {expanded === r.seq ? (
                  <pre className="log-json">{JSON.stringify(r, null, 2)}</pre>
                ) : null}
              </li>
            ))}
          </ol>
        )
      ) : null}
    </section>
  );
}

