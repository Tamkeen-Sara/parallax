import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { alertClip, alertEvidence, alertSentence, alertTitle, isClosed, takenBy, touchedBy } from "../alerts";
import { api, type AlertStep, type RuleKind, type Severity, type SiteAlert } from "../api";
import { useSite } from "../cameras";
import { CameraFilterNote } from "../components/CameraFilterNote";
import { ClipButton, ClipPlayer, Empty, ErrorNote, Loading, PageHeader, SeverityBadge } from "../components/ui";
import { useToast } from "../motion";
import { useSession } from "../session";
import { useLiveTopic } from "../useLive";
import { fmtDateTime } from "../util";

// The alert centre (/monitor/alerts): every alert the site's rules raised, of all five kinds, with the
// steps a guard takes on it. It follows the approved phone design: three tabs, one card per alert and
// two large buttons, and the same cards sit in columns on a wide screen. The first tap says "I'm on
// it", so others see it is taken; the alert then ends as resolved or as a false alarm. Both endings
// are final on the server, so each asks once, with room for a note. No picture is shown on the card,
// because an alert never carries pixels; the clip is cut from the recording when someone asks for it.

type Tab = "open" | "mine" | "closed";
const KIND_LABELS: Record<RuleKind, string> = { anomaly: "Anomaly", identity: "Watchlist", movement: "Movement", analytics: "Measured limit", health: "Camera health" };
const PAGE = 20;
const FETCH = 300;
const DONE: Record<AlertStep, string> = { acknowledge: "You are on it", resolve: "Alert resolved", "false-alarm": "Marked as a false alarm" };

const RANK: Record<Severity, number> = { critical: 4, high: 3, medium: 2, low: 1, info: 0 };
const worstFirst = (x: SiteAlert, y: SiteAlert) => RANK[y.severity] - RANK[x.severity] || y.ts - x.ts;

function replaceIn(list: SiteAlert[], a: SiteAlert): SiteAlert[] {
  const rest = list.filter((x) => x.alert_id !== a.alert_id);
  // A live message carries the stored alert only, so what the list call added (who decided) is kept.
  return [{ ...list.find((x) => x.alert_id === a.alert_id), ...a }, ...rest].sort((x, y) => y.ts - x.ts);
}

function ClosingForm({ step, busy, onCancel, onSubmit }: { step: "resolve" | "false-alarm"; busy: boolean; onCancel: () => void; onSubmit: (note: string) => void }) {
  const [note, setNote] = useState("");
  const wrong = step === "false-alarm";
  return (
    <form
      className="alert-close"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit(note.trim());
      }}
    >
      <label className="field">
        <span>{wrong ? "What was it really? (optional)" : "What was done? (optional)"}</span>
        <textarea value={note} onChange={(e) => setNote(e.target.value)} rows={2} maxLength={2000} autoFocus />
      </label>
      <p className="muted small">{wrong ? "The evidence is kept as feedback for the module that raised it. This cannot be undone." : "This closes the alert and cannot be undone."}</p>
      <div className="alert-actions">
        <button type="submit" className="btn btn-primary" disabled={busy}>
          {wrong ? "Mark as false alarm" : "Resolve"}
        </button>
        <button type="button" className="btn" onClick={onCancel} disabled={busy}>
          Back
        </button>
      </div>
    </form>
  );
}

function AlertCard({ a, fresh, onChange }: { a: SiteAlert; fresh: boolean; onChange: (a: SiteAlert | null) => void }) {
  const { cameraName } = useSite();
  const { canAct } = useSession();
  const toast = useToast();
  const [busy, setBusy] = useState(false);
  const [closing, setClosing] = useState<"resolve" | "false-alarm" | null>(null);
  const [clip, setClip] = useState(false);
  const evidence = alertEvidence(a);
  const subject = alertClip(a);
  const by = takenBy(a);
  const last = a.history[a.history.length - 1];

  const step = async (s: AlertStep, note = "") => {
    setBusy(true);
    try {
      const next = await api.alertStep(a.alert_id, s, note);
      toast(DONE[s]);
      setClosing(null);
      onChange(next);
    } catch (e) {
      // Usually someone else took the step first; the list is read again so the card shows who.
      toast(e instanceof Error ? e.message : String(e), "error");
      onChange(null);
    } finally {
      setBusy(false);
    }
  };

  return (
    <li className={`panel alert-card sevline-${a.severity}${fresh ? " fresh" : ""}`} aria-label={alertTitle(a)}>
      <div className="alert-top">
        <h2>{alertTitle(a)}</h2>
        <SeverityBadge severity={a.severity} />
      </div>
      <p className="muted small alert-where">
        {a.camera_id ? `${cameraName(a.camera_id)}, ` : ""}
        <span className="num">{fmtDateTime(a.ts)}</span>
      </p>
      <p className="alert-text">{alertSentence(a)}</p>
      <p className="muted small">
        {KIND_LABELS[a.kind]} rule: {a.rule_name}
      </p>
      {isClosed(a) ? (
        <p className="small alert-state">
          {a.state === "resolved" ? "Resolved" : "False alarm, marked"} by {last?.by}
          {last?.note ? `: ${last.note}` : "."}
        </p>
      ) : (
        <p className="small alert-state">{by ? `${by} is on it.` : "Nobody has taken it yet."}</p>
      )}
      <div className="alert-links">
        {subject ? <ClipButton onClick={() => setClip(true)} /> : null}
        {evidence ? <Link to={evidence.to}>{evidence.label}</Link> : null}
      </div>
      {!canAct || isClosed(a) ? null : closing ? (
        <ClosingForm step={closing} busy={busy} onCancel={() => setClosing(null)} onSubmit={(note) => step(closing, note)} />
      ) : (
        <div className="alert-actions">
          {a.state === "raised" ? (
            <button type="button" className="btn btn-primary" disabled={busy} onClick={() => step("acknowledge")}>
              I&apos;m on it
            </button>
          ) : (
            <button type="button" className="btn btn-primary" disabled={busy} onClick={() => setClosing("resolve")}>
              Resolve
            </button>
          )}
          <button type="button" className="btn" disabled={busy} onClick={() => setClosing("false-alarm")}>
            False alarm
          </button>
        </div>
      )}
      {clip && subject ? <ClipPlayer subject={subject} caption={`${alertTitle(a)}, ${fmtDateTime(a.ts)}`} onClose={() => setClip(false)} /> : null}
    </li>
  );
}

export default function AlertsPage() {
  const { session } = useSession();
  const { showsCamera } = useSite();
  const me = session?.pseudonym ?? "";
  const [items, setItems] = useState<SiteAlert[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("open");
  const [kind, setKind] = useState<RuleKind | "">("");
  const [limit, setLimit] = useState(PAGE);
  const fresh = useRef(new Set<string>());

  // Open alerts are asked for by state, so a long history of closed ones can never push them out.
  const load = () => {
    Promise.all([api.alerts({ state: "raised", limit: FETCH }), api.alerts({ state: "acknowledged", limit: FETCH }), api.alerts({ state: "resolved", limit: FETCH }), api.alerts({ state: "false_alarm", limit: FETCH })])
      .then((lists) => {
        setItems(lists.flat().sort((x, y) => y.ts - x.ts));
        setError(null);
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)));
  };
  useEffect(load, []);
  useLiveTopic<SiteAlert>("alert_raised", (a) => {
    fresh.current.add(a.alert_id);
    setItems((prev) => replaceIn(prev ?? [], a));
  });
  useLiveTopic<SiteAlert>("alert_update", (a) => setItems((prev) => replaceIn(prev ?? [], a)));

  const { lists, counts } = useMemo(() => {
    const seen = (items ?? []).filter((a) => !a.camera_id || showsCamera(a.camera_id));
    const inTab: Record<Tab, SiteAlert[]> = {
      // What nobody has taken comes before what someone is already handling, and the most severe comes
      // first in each part, so a run of camera notices never hides a person in trouble.
      open: [...seen.filter((a) => a.state === "raised").sort(worstFirst), ...seen.filter((a) => a.state === "acknowledged").sort(worstFirst)],
      mine: seen.filter((a) => touchedBy(a, me)),
      closed: seen.filter(isClosed),
    };
    const byKind = (l: SiteAlert[]) => (kind ? l.filter((a) => a.kind === kind) : l);
    return { lists: { open: byKind(inTab.open), mine: byKind(inTab.mine), closed: byKind(inTab.closed) }, counts: { open: inTab.open.length } };
  }, [items, kind, me, showsCamera]);

  const shown = lists[tab];
  const choose = (t: Tab) => {
    setTab(t);
    setLimit(PAGE);
  };
  const tabs: [Tab, string][] = [
    ["open", `Open ${counts.open}`],
    ["mine", "Mine"],
    ["closed", "Closed"],
  ];
  const empty: Record<Tab, string> = { open: "No open alerts.", mine: "You have not taken any alert yet.", closed: "No alert has been closed yet." };

  return (
    <div className="page alerts-page">
      <PageHeader title="Alerts" sub="Everything this site's rules raised. Take an alert so others know you are on it, then close it as resolved or as a false alarm." />
      <CameraFilterNote />
      <div className="alert-bar">
        <div className="seg" role="group" aria-label="Which alerts">
          {tabs.map(([t, label]) => (
            <button key={t} type="button" aria-pressed={tab === t} onClick={() => choose(t)}>
              {label}
            </button>
          ))}
        </div>
        <label className="alert-kind">
          <span>Kind</span>
          <select
            value={kind}
            onChange={(e) => {
              setKind(e.target.value as RuleKind | "");
              setLimit(PAGE);
            }}
          >
            <option value="">All kinds</option>
            {(Object.keys(KIND_LABELS) as RuleKind[]).map((k) => (
              <option key={k} value={k}>
                {KIND_LABELS[k]}
              </option>
            ))}
          </select>
        </label>
      </div>
      {error ? <ErrorNote message={error} onRetry={load} /> : null}
      {items === null ? (
        error ? null : <Loading label="Loading alerts" />
      ) : shown.length === 0 ? (
        <Empty title={empty[tab]}>{tab === "open" ? "New alerts appear here as soon as a rule raises them." : kind ? "Choose all kinds to see the rest." : null}</Empty>
      ) : (
        <ol className="alert-cards">
          {shown.slice(0, limit).map((a) => (
            <AlertCard key={a.alert_id} a={a} fresh={fresh.current.has(a.alert_id)} onChange={(next) => (next ? setItems((prev) => replaceIn(prev ?? [], next)) : load())} />
          ))}
        </ol>
      )}
      {shown.length > limit ? (
        <button type="button" className="btn btn-quiet queue-more" onClick={() => setLimit((l) => l + PAGE)}>
          Show more ({shown.length - limit} left)
        </button>
      ) : null}
      <p className="muted small">
        Alerts also pop up on every screen, for the kinds and severities you chose in <Link to="/profile/notifications">Notifications</Link>. Something flagged that no rule has confirmed yet is listed
        under <Link to="/investigate/events">Events</Link>.
      </p>
    </div>
  );
}
