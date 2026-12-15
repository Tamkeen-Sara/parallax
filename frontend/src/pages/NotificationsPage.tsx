import { useEffect, useState } from "react";
import { api, type MyNotifications, type NotifyPreference, type PushDevice, type RuleKind, type Severity } from "../api";
import { AsyncBlock, PageHeader } from "../components/ui";
import { pushUnsupportedReason, turnOnPush } from "../push";
import { useAsync } from "../util";

// Profile, notifications (/profile/notifications): which alerts reach you on this site, and the
// devices registered for phone push. An alert rule decides who may receive an alert; here each
// person narrows that to the kinds and severities they want, per site. Nothing here widens it.
// Push needs a Firebase project on the site; when there is none the page says why.

const KIND_TEXT: Record<RuleKind, string> = {
  anomaly: "Anomalies such as a fall or a fight",
  identity: "Sightings of watched people",
  movement: "Movement such as entering a zone",
  analytics: "Analytics such as a crowd above a limit",
  health: "Camera health such as a feed going offline",
};

const SEVERITY_TEXT: Record<Severity, string> = {
  info: "Every severity",
  low: "Low and above",
  medium: "Medium and above",
  high: "High and critical",
  critical: "Critical only",
};

function Devices({ devices, onRemoved }: { devices: PushDevice[]; onRemoved: () => void }) {
  const [asking, setAsking] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  if (!devices.length) return <p className="small">No device of yours is registered on this site.</p>;
  return (
    <>
      <ul className="notify-devices">
        {devices.map((d) => (
          <li key={d.token_id} className="notify-device">
            <span>
              <strong>{d.platform === "web" ? "Browser" : d.platform}</strong>{" "}
              <span className="muted small">registered {new Date(d.registered_at * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })}</span>
            </span>
            {asking === d.token_id ? (
              <span className="notify-confirm">
                <span className="small">Stop push to this device?</span>
                <button
                  type="button"
                  className="btn notify-remove"
                  onClick={() =>
                    void api
                      .removeDevice(d.token_id)
                      .then(() => {
                        setAsking(null);
                        onRemoved();
                      })
                      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
                  }
                >
                  Remove
                </button>
                <button type="button" className="btn" onClick={() => setAsking(null)}>
                  Keep
                </button>
              </span>
            ) : (
              <button type="button" className="btn" onClick={() => setAsking(d.token_id)}>
                Remove
              </button>
            )}
          </li>
        ))}
      </ul>
      {error ? (
        <p className="small job-failed" role="alert">
          {error}
        </p>
      ) : null}
    </>
  );
}

function Choice({ d, onSaved }: { d: MyNotifications; onSaved: () => void }) {
  const initial: NotifyPreference = d.preference ?? { kinds: d.kinds, min_severity: "info" };
  const [kinds, setKinds] = useState<RuleKind[]>(initial.kinds);
  const [sev, setSev] = useState<Severity>(initial.min_severity);
  const [note, setNote] = useState<{ ok: boolean; text: string } | null>(null);
  useEffect(() => {
    setKinds(initial.kinds);
    setSev(initial.min_severity);
    // Reset only when the saved choice itself changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [d.preference?.updated_at]);
  const toggle = (k: RuleKind) => setKinds((ks) => (ks.includes(k) ? ks.filter((x) => x !== k) : [...ks, k]));
  return (
    <form
      className="notify-choice"
      aria-label="Alerts you receive"
      onSubmit={(e) => {
        e.preventDefault();
        setNote(null);
        api
          .saveNotifications({ kinds, min_severity: sev })
          .then(() => {
            setNote({ ok: true, text: kinds.length ? "Saved." : "Saved. No alert will reach you on this site until you choose a kind." });
            onSaved();
          })
          .catch((err: unknown) => setNote({ ok: false, text: err instanceof Error ? err.message : String(err) }));
      }}
    >
      <p className="small">
        {d.preference
          ? "Only alerts of the kinds ticked, at or above the severity chosen, reach you on this site, and only when an alert rule names you or your role."
          : "You have not chosen yet, so you receive every alert a rule sends you on this site."}
      </p>
      <fieldset>
        <legend>Kinds of alert</legend>
        {d.kinds.map((k) => (
          <label key={k} className="notify-kind">
            <input type="checkbox" checked={kinds.includes(k)} onChange={() => toggle(k)} /> {KIND_TEXT[k] ?? k}
          </label>
        ))}
      </fieldset>
      <label>
        Severity{" "}
        <select value={sev} onChange={(e) => setSev(e.target.value as Severity)}>
          {d.severities.map((s) => (
            <option key={s} value={s}>
              {SEVERITY_TEXT[s] ?? s}
            </option>
          ))}
        </select>
      </label>
      <div className="notify-actions">
        <button type="submit" className="btn btn-primary">
          Save
        </button>
        {note ? (
          <span className={`small ${note.ok ? "" : "job-failed"}`} role={note.ok ? "status" : "alert"}>
            {note.text}
          </span>
        ) : null}
      </div>
    </form>
  );
}

// Registers this browser for push: permission, the Firebase token, then the server.
function TurnOnPush({ onRegistered }: { onRegistered: () => void }) {
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const why = pushUnsupportedReason();
  if (why) return <p className="small">This browser cannot be registered: {why}.</p>;
  return (
    <div className="notify-turn-on">
      <button
        type="button"
        className="btn btn-primary"
        disabled={busy}
        onClick={() => {
          setBusy(true);
          setError(null);
          void turnOnPush()
            .then(() => {
              setDone(true);
              onRegistered();
            })
            .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
            .finally(() => setBusy(false));
        }}
      >
        {busy ? "Turning on notifications" : "Turn on notifications"}
      </button>
      {done ? (
        <p className="small" role="status">
          This browser now receives alert notifications on this site.
        </p>
      ) : null}
      {error ? (
        <p className="small job-failed" role="alert">
          {error}
        </p>
      ) : null}
    </div>
  );
}

export default function NotificationsPage() {
  const state = useAsync(() => api.myNotifications(), []);
  return (
    <div className="page">
      <PageHeader
        title="Notifications"
        sub="Choose which alerts reach you on this site, and see the devices registered for phone push. Each site keeps its own choice."
      />
      <AsyncBlock state={state} empty={null}>
        {(d) => (
          <>
            <section className="panel" aria-labelledby="notify-choice">
              <h2 className="panel-title" id="notify-choice">
                Alerts you receive on <span className="mono">{d.site}</span>
              </h2>
              <Choice d={d} onSaved={state.reload} />
            </section>
            <section className="panel" aria-labelledby="notify-push">
              <h2 className="panel-title" id="notify-push">
                Phone push
              </h2>
              {d.push.available ? (
                <p className="small">
                  Push is on for this site. Turn on notifications to register this browser; on a campus site a push says only that an alert is waiting,
                  never what the cameras saw.
                </p>
              ) : (
                <p className="small">Push is not available on this site: {d.push.reason}. Alerts still reach you in the web app.</p>
              )}
              {d.push.available ? <TurnOnPush onRegistered={state.reload} /> : null}
              <Devices devices={d.devices} onRemoved={state.reload} />
            </section>
          </>
        )}
      </AsyncBlock>
    </div>
  );
}
