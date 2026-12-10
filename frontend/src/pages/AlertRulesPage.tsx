import { useMemo, useState } from "react";
import { api, type AlertRule, type Recipient, type RuleKind, type Severity } from "../api";
import { Empty, ErrorNote, Loading, PageHeader, SeverityBadge } from "../components/ui";
import { useToast } from "../motion";
import { useAsync } from "../util";

// Admin, alert rules (/admin/rules): the rules the alert engine evaluates on this site. A rule is
// data, never code: a kind, a condition whose fields depend on the kind, a severity, a cooldown
// and who receives it. The server validates every rule and refuses any that uses attire, so this
// page shows the server's reason instead of repeating its checks. Every save and delete is logged.

const KINDS: { kind: RuleKind; label: string; text: string }[] = [
  { kind: "anomaly", label: "Anomaly", text: "An event from Module 1 or the agent, by kind, status and score." },
  { kind: "identity", label: "Identity", text: "A confident Module 2 match of someone on the watchlist or a named id." },
  { kind: "movement", label: "Movement", text: "What tracked people do inside a zone of one camera." },
  { kind: "analytics", label: "Analytics", text: "A measured value such as occupancy crossing a threshold." },
  { kind: "health", label: "Health", text: "The platform's own state: a camera offline, frozen or dropping frames." },
];
const SEVERITIES: Severity[] = ["info", "low", "medium", "high", "critical"];
const ROLES = ["operator", "viewer", "site_admin", "admin"];

type FieldType = "list" | "number" | "text" | "bool" | "select" | "points" | "pair" | "camera";
interface Field {
  key: string;
  label: string;
  type: FieldType;
  options?: string[];
  help?: string;
  when?: (c: Record<string, string | boolean>) => boolean;
}

const moveType = (t: string) => (c: Record<string, string | boolean>) => c.type === t;

const FIELDS: Record<RuleKind, Field[]> = {
  anomaly: [
    { key: "event_kinds", label: "Event kinds", type: "list", help: "Comma separated, such as fall. Empty means any kind." },
    { key: "statuses", label: "Statuses", type: "list", help: "Empty means confirmed and abnormal, the confident outcomes of the cascade." },
    { key: "min_score", label: "Lowest score", type: "number" },
  ],
  identity: [
    { key: "watchlist", label: "Anyone on the watchlist", type: "bool" },
    { key: "identities", label: "Identities", type: "list", help: "Pseudonymous ids such as P17, comma separated." },
    { key: "routes", label: "Deciding channels", type: "list", help: "Such as face or appearance. Empty means any channel." },
    { key: "min_score", label: "Lowest score", type: "number" },
  ],
  movement: [
    { key: "camera_id", label: "Camera", type: "camera" },
    { key: "type", label: "Movement", type: "select", options: ["zone_entry", "loitering", "wrong_way", "after_hours"] },
    { key: "zone", label: "Zone", type: "points", help: "Pixel points as x,y; x,y; x,y. Empty means the whole frame." },
    { key: "dwell_s", label: "Dwell (s)", type: "number", when: moveType("loitering") },
    { key: "direction", label: "Allowed direction", type: "pair", help: "A vector dx, dy in image coordinates.", when: moveType("wrong_way") },
    { key: "min_travel_px", label: "Least travel (px)", type: "number", when: moveType("wrong_way") },
    { key: "hours", label: "Open hours", type: "pair", help: "Start, end in footage local time, as decimal hours such as 7.5, 18.", when: moveType("after_hours") },
  ],
  analytics: [
    { key: "metric", label: "Metric", type: "text", help: "Such as occupancy." },
    { key: "op", label: "Comparison", type: "select", options: [">", ">=", "<", "<="] },
    { key: "threshold", label: "Threshold", type: "number" },
    { key: "camera_id", label: "Camera", type: "camera", help: "Empty means every camera." },
  ],
  health: [
    { key: "check", label: "Check", type: "select", options: ["offline", "frozen", "dropped_frames"] },
    { key: "after_s", label: "Unchanged for (s)", type: "number", when: (c) => c.check === "frozen" },
    { key: "max_drop_rate", label: "Highest drop rate", type: "number", help: "A share between 0 and 1.", when: (c) => c.check === "dropped_frames" },
  ],
};

const DEFAULTS: Record<RuleKind, Record<string, unknown>> = {
  anomaly: { statuses: ["confirmed", "abnormal"] },
  identity: { watchlist: true },
  movement: { type: "zone_entry" },
  analytics: { metric: "occupancy", op: ">" },
  health: { check: "offline" },
};

function toText(v: unknown, type: FieldType): string | boolean {
  if (type === "bool") return v === true;
  if (v === undefined || v === null) return "";
  if (type === "points") return (v as number[][]).map((p) => p.join(",")).join("; ");
  if (Array.isArray(v)) return v.join(", ");
  return String(v);
}

/** Turns one field's text back into its condition value; undefined drops the key. */
function fromText(text: string | boolean, f: Field): unknown {
  if (f.type === "bool") return text === true ? true : undefined;
  const s = String(text).trim();
  if (!s) return undefined;
  const num = (x: string) => {
    const n = Number(x.trim());
    if (!Number.isFinite(n)) throw new Error(`${f.label} must be numbers.`);
    return n;
  };
  if (f.type === "number") return num(s);
  if (f.type === "list") return s.split(",").map((x) => x.trim()).filter(Boolean);
  if (f.type === "pair") return s.split(",").map(num);
  if (f.type === "points") return s.split(";").filter((p) => p.trim()).map((p) => p.split(",").map(num));
  return s;
}

interface Draft {
  rule_id?: string;
  name: string;
  kind: RuleKind;
  severity: Severity;
  cooldown_s: string;
  enabled: boolean;
  fields: Record<string, string | boolean>;
  extra: Record<string, unknown>;
  recipients: Recipient[];
}

function draftOf(rule: AlertRule | null, kind: RuleKind = "anomaly"): Draft {
  const k = rule?.kind ?? kind;
  const cond = rule?.condition ?? DEFAULTS[k];
  const known = new Set(FIELDS[k].map((f) => f.key));
  return {
    ...(rule ? { rule_id: rule.rule_id } : {}),
    name: rule?.name ?? "",
    kind: k,
    severity: rule?.severity ?? "medium",
    cooldown_s: String(rule?.cooldown_s ?? 300),
    enabled: rule?.enabled ?? true,
    fields: Object.fromEntries(FIELDS[k].map((f) => [f.key, toText(cond[f.key], f.type)])),
    // Condition keys this page has no field for are kept as they were.
    extra: Object.fromEntries(Object.entries(cond).filter(([key]) => !known.has(key))),
    recipients: rule?.recipients ?? [{ role: "operator", channels: ["web"], min_severity: "info" }],
  };
}

function build(d: Draft): Partial<AlertRule> {
  const condition: Record<string, unknown> = { ...d.extra };
  for (const f of FIELDS[d.kind]) {
    if (f.when && !f.when(d.fields)) continue;
    const v = fromText(d.fields[f.key] ?? "", f);
    if (v !== undefined) condition[f.key] = v;
  }
  const cooldown = Number(d.cooldown_s);
  if (!Number.isFinite(cooldown) || cooldown < 0) throw new Error("The cooldown is a number of seconds, 0 or more.");
  return {
    ...(d.rule_id ? { rule_id: d.rule_id } : {}),
    name: d.name.trim(),
    kind: d.kind,
    severity: d.severity,
    cooldown_s: cooldown,
    enabled: d.enabled,
    condition,
    recipients: d.recipients.map((r) => (r.role ? { role: r.role, channels: r.channels, min_severity: r.min_severity } : { pseudonym: r.pseudonym ?? "", channels: r.channels, min_severity: r.min_severity })),
  };
}

const list = (v: unknown) => (Array.isArray(v) ? v.join(", ") : "");

/** One plain sentence for what a rule waits for. */
export function describe(rule: AlertRule, camera: (id: string) => string): string {
  const c = rule.condition as Record<string, unknown>;
  const score = typeof c.min_score === "number" ? `, score at least ${c.min_score}` : "";
  switch (rule.kind) {
    case "anomaly":
      return `${list(c.event_kinds) || "any event"} that is ${list(c.statuses) || "confirmed, abnormal"}${score}`;
    case "identity": {
      const who = [c.watchlist === true ? "anyone on the watchlist" : "", list(c.identities)].filter(Boolean).join(" or ");
      return `${who} recognised${list(c.routes) ? ` by ${list(c.routes)}` : ""}${score}`;
    }
    case "movement": {
      const where = `${camera(String(c.camera_id ?? ""))}${Array.isArray(c.zone) && c.zone.length ? ", in a zone" : ""}`;
      if (c.type === "loitering") return `someone stays over ${c.dwell_s} s on ${where}`;
      if (c.type === "wrong_way") return `someone moves against the set direction on ${where}`;
      if (c.type === "after_hours") return `anyone present outside ${list(c.hours).replace(", ", " to ")} h on ${where}`;
      return `someone enters ${where}`;
    }
    case "analytics":
      return `${c.metric} ${c.op} ${c.threshold}${c.camera_id ? ` on ${camera(String(c.camera_id))}` : ""}`;
    case "health":
      if (c.check === "frozen") return `a camera picture unchanged for ${c.after_s ?? 30} s`;
      if (c.check === "dropped_frames") return `a camera drops more than ${c.max_drop_rate} of its frames`;
      return "a camera goes offline";
  }
}

const who = (r: Recipient) => `${r.role ? r.role.replace("_", " ") + "s" : r.pseudonym} by ${r.channels.join(" and ")}${r.min_severity !== "info" ? ` from ${r.min_severity}` : ""}`;

/** Facts that meet the condition of ``r``, so a scripted signal shows the rule firing end to end. */
export function factsFor(r: AlertRule): Record<string, unknown> {
  const c = r.condition as Record<string, unknown>;
  const num = (v: unknown, d: number) => (typeof v === "number" ? v : Number(v ?? d));
  switch (r.kind) {
    case "anomaly":
      return { event_kind: (c.event_kinds as string[] | undefined)?.[0] ?? "fall", outcome: "confirmed", score: 1 };
    case "identity":
      return { global_id: (c.identities as string[] | undefined)?.[0] ?? "P1", verdict: "known", score: 1, on_watchlist: c.watchlist === true,
               ...((c.routes as string[] | undefined)?.length ? { route: (c.routes as string[])[0] } : {}) };
    case "movement":
      return { rule_id: r.rule_id, type: c.type };
    case "analytics": {
      const t = num(c.threshold, 0);
      return { metric: c.metric, value: c.op === "<" || c.op === "<=" ? t - 1 : t + 1 };
    }
    case "health":
      return { check: c.check, seconds: num(c.after_s, 30) + 1, rate: num(c.max_drop_rate, 0.2) + 0.1 };
  }
}

function TestRules({ rules, firstCamera }: { rules: AlertRule[]; firstCamera: string | null }) {
  const [out, setOut] = useState<Partial<Record<RuleKind, string>>>({});
  const [busy, setBusy] = useState<RuleKind | null>(null);
  const send = async (kind: RuleKind) => {
    const rule = rules.find((r) => r.kind === kind && r.enabled);
    if (!rule) {
      setOut((o) => ({ ...o, [kind]: "No rule of this kind is on, so nothing would alert." }));
      return;
    }
    setBusy(kind);
    try {
      const camera = ((rule.condition as Record<string, unknown>).camera_id as string | undefined) || firstCamera;
      const res = await api.testSignal({ kind, camera_id: camera, subject: `test:${kind}:${Date.now()}`, facts: factsFor(rule) });
      setOut((o) => ({
        ...o,
        [kind]: res.raised.length
          ? `Raised ${res.raised.map((a) => `${a.rule_name} (${a.severity})`).join(", ")}. It is in the alert centre and reached its recipients.`
          : `Checked ${res.rules_checked.length} rules and none fired; the cooldown may still be running.`,
      }));
    } catch (e) {
      setOut((o) => ({ ...o, [kind]: e instanceof Error ? e.message : String(e) }));
    } finally {
      setBusy(null);
    }
  };
  return (
    <section className="panel rule-test" aria-labelledby="rule-test-title">
      <h2 className="panel-title" id="rule-test-title">
        Test the rules
      </h2>
      <p className="small">
        Sends one scripted signal of a kind through the alert engine, made to meet the first rule of that kind that is on. The alert it raises is real and goes to
        the rule's recipients; the signal is logged as a test, never as footage.
      </p>
      <ul className="rule-test-list">
        {KINDS.map((k) => (
          <li key={k.kind}>
            <button type="button" className="btn btn-small" disabled={busy !== null} onClick={() => void send(k.kind)}>
              Test {k.label.toLowerCase()}
            </button>
            {out[k.kind] ? <span className="small" role="status">{out[k.kind]}</span> : null}
          </li>
        ))}
      </ul>
    </section>
  );
}

export default function AlertRulesPage() {
  const toast = useToast();
  const rules = useAsync(() => api.alertRules(), [], 30000);
  const cams = useAsync(() => api.cameras(), []);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [removing, setRemoving] = useState<string | null>(null);

  const names = useMemo(() => new Map((cams.data ?? []).map((c) => [c.camera_id, c.name])), [cams.data]);
  const camera = (id: string) => (id ? `${names.get(id) ?? id}` : "every camera");

  const call = async (fn: () => Promise<unknown>, done: string) => {
    setBusy(true);
    try {
      await fn();
      toast(done);
      rules.reload();
      return true;
    } catch (e) {
      toast(e instanceof Error ? e.message : String(e), "error");
      return false;
    } finally {
      setBusy(false);
    }
  };

  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!draft) return;
    setFormError(null);
    let body: Partial<AlertRule>;
    try {
      body = build(draft);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : String(err));
      return;
    }
    setBusy(true);
    try {
      const saved = await api.saveRule(body);
      toast(`Saved ${saved.name}`);
      setDraft(null);
      rules.reload();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const set = (patch: Partial<Draft>) => setDraft((d) => (d ? { ...d, ...patch } : d));
  const setField = (key: string, v: string | boolean) => setDraft((d) => (d ? { ...d, fields: { ...d.fields, [key]: v } } : d));
  const setRecipient = (i: number, patch: Partial<Recipient>) =>
    setDraft((d) => (d ? { ...d, recipients: d.recipients.map((r, j) => (j === i ? { ...r, ...patch } : r)) } : d));

  const editor = draft ? (
    <form className="panel rule-form" onSubmit={save} aria-label={draft.rule_id ? `Edit ${draft.name}` : "New alert rule"}>
      <h2 className="panel-title">{draft.rule_id ? `Edit ${draft.name}` : "New alert rule"}</h2>
      <div className="rule-grid">
        <label className="field rule-name">
          <span>Name</span>
          <input value={draft.name} onChange={(e) => set({ name: e.target.value })} required maxLength={120} />
        </label>
        <label className="field">
          <span>Kind</span>
          <select
            value={draft.kind}
            disabled={Boolean(draft.rule_id)}
            onChange={(e) => {
              const k = e.target.value as RuleKind;
              setDraft((d) => (d ? { ...draftOf(null, k), name: d.name, severity: d.severity, cooldown_s: d.cooldown_s, enabled: d.enabled, recipients: d.recipients } : d));
            }}
          >
            {KINDS.map((k) => (
              <option key={k.kind} value={k.kind}>
                {k.label}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Severity</span>
          <select value={draft.severity} onChange={(e) => set({ severity: e.target.value as Severity })}>
            {SEVERITIES.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Cooldown (s)</span>
          <input inputMode="decimal" value={draft.cooldown_s} onChange={(e) => set({ cooldown_s: e.target.value })} />
        </label>
        <label className="field rule-check">
          <input type="checkbox" checked={draft.enabled} onChange={(e) => set({ enabled: e.target.checked })} />
          <span>Enabled</span>
        </label>
      </div>
      <p className="muted small">{KINDS.find((k) => k.kind === draft.kind)?.text}</p>

      <fieldset className="rule-fieldset">
        <legend>Condition</legend>
        <div className="rule-grid">
          {FIELDS[draft.kind]
            .filter((f) => !f.when || f.when(draft.fields))
            .map((f) => {
              const v = draft.fields[f.key] ?? "";
              if (f.type === "bool")
                return (
                  <label key={f.key} className="field rule-check">
                    <input type="checkbox" checked={v === true} onChange={(e) => setField(f.key, e.target.checked)} />
                    <span>{f.label}</span>
                  </label>
                );
              const control =
                f.type === "select" || f.type === "camera" ? (
                  <select value={String(v)} onChange={(e) => setField(f.key, e.target.value)}>
                    {f.type === "camera" ? <option value="">{f.key === "camera_id" && draft.kind === "movement" ? "Choose a camera" : "Every camera"}</option> : null}
                    {(f.type === "camera" ? (cams.data ?? []).map((c) => c.camera_id) : f.options ?? []).map((o) => (
                      <option key={o} value={o}>
                        {f.type === "camera" ? camera(o) : o.replace("_", " ")}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input value={String(v)} inputMode={f.type === "number" ? "decimal" : undefined} onChange={(e) => setField(f.key, e.target.value)} />
                );
              return (
                <label key={f.key} className={`field${f.type === "points" || f.type === "list" ? " rule-wide" : ""}`}>
                  <span>{f.label}</span>
                  {control}
                  {f.help ? <small className="muted">{f.help}</small> : null}
                </label>
              );
            })}
        </div>
        {Object.keys(draft.extra).length ? (
          <p className="muted small">Kept as they were: {Object.keys(draft.extra).join(", ")}.</p>
        ) : null}
      </fieldset>

      <fieldset className="rule-fieldset">
        <legend>Recipients</legend>
        {draft.recipients.map((r, i) => (
          <div key={i} className="rule-recipient" role="group" aria-label={`Recipient ${i + 1}`}>
            <select
              aria-label="Recipient type"
              value={r.role ? "role" : "account"}
              onChange={(e) => setRecipient(i, e.target.value === "role" ? { role: "operator", pseudonym: null } : { role: null, pseudonym: "" })}
            >
              <option value="role">Everyone with a role</option>
              <option value="account">One account</option>
            </select>
            {r.role ? (
              <select aria-label="Role" value={r.role} onChange={(e) => setRecipient(i, { role: e.target.value })}>
                {ROLES.map((x) => (
                  <option key={x} value={x}>
                    {x.replace("_", " ")}
                  </option>
                ))}
              </select>
            ) : (
              <input aria-label="Account pseudonym" placeholder="Account pseudonym" value={r.pseudonym ?? ""} onChange={(e) => setRecipient(i, { pseudonym: e.target.value })} />
            )}
            {(["web", "push"] as const).map((ch) => (
              <label key={ch} className="rule-check">
                <input
                  type="checkbox"
                  checked={r.channels.includes(ch)}
                  onChange={(e) => setRecipient(i, { channels: e.target.checked ? [...r.channels, ch] : r.channels.filter((x) => x !== ch) })}
                />
                <span>{ch}</span>
              </label>
            ))}
            <select aria-label="From severity" value={r.min_severity} onChange={(e) => setRecipient(i, { min_severity: e.target.value as Severity })}>
              {SEVERITIES.map((s) => (
                <option key={s} value={s}>
                  from {s}
                </option>
              ))}
            </select>
            <button type="button" className="btn btn-small btn-quiet" onClick={() => set({ recipients: draft.recipients.filter((_, j) => j !== i) })}>
              Remove
            </button>
          </div>
        ))}
        <button
          type="button"
          className="btn btn-small btn-quiet"
          onClick={() => set({ recipients: [...draft.recipients, { role: "operator", channels: ["web"], min_severity: "info" }] })}
        >
          Add a recipient
        </button>
        <p className="muted small">Push on a campus site carries a fixed message and the alert id only, never what was seen.</p>
      </fieldset>

      {formError ? (
        <p className="watch-error" role="alert">
          {formError}
        </p>
      ) : null}
      <div className="rule-buttons">
        <button type="submit" className="btn" disabled={busy || !draft.name.trim()}>
          Save rule
        </button>
        <button type="button" className="btn btn-quiet" onClick={() => setDraft(null)}>
          Cancel
        </button>
      </div>
    </form>
  ) : null;

  return (
    <div className="page">
      <PageHeader
        title="Alert rules"
        sub="What raises an alert on this site and who receives it. Rules are data the engine evaluates; every change is logged with who made it."
        actions={
          draft ? null : (
            <button type="button" className="btn" onClick={() => (setFormError(null), setDraft(draftOf(null)))}>
              New rule
            </button>
          )
        }
      />
      <p className="watch-warn" role="note">
        Attire is a search attribute and an evaluation slice, never an alert rule. The server refuses any rule whose name or condition mentions clothing.
      </p>
      {editor}
      {rules.error ? (
        <ErrorNote message={rules.error} onRetry={rules.reload} />
      ) : !rules.data ? (
        <Loading />
      ) : rules.data.length === 0 ? (
        <Empty title="No rules">Nothing alerts on this site until a rule is added.</Empty>
      ) : (
        <div className="table-wrap">
          <table className="table rule-table">
            <thead>
              <tr>
                <th>Rule</th>
                <th>Alerts when</th>
                <th>Severity</th>
                <th className="num">Cooldown</th>
                <th>Recipients</th>
                <th>
                  <span className="visually-hidden">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rules.data.map((r) => (
                <tr key={r.rule_id} className={r.enabled ? "" : "rule-off"}>
                  <td>
                    <strong>{r.name}</strong>
                    <div className="muted small">
                      {KINDS.find((k) => k.kind === r.kind)?.label} · {r.enabled ? "on" : "off"}
                    </div>
                  </td>
                  <td className="small">{describe(r, camera)}</td>
                  <td>
                    <SeverityBadge severity={r.severity} />
                  </td>
                  <td className="num">{r.cooldown_s ? `${Math.round(r.cooldown_s)} s` : "none"}</td>
                  <td className="small">{r.recipients.length ? r.recipients.map(who).join("; ") : <span className="watch-expired">nobody</span>}</td>
                  <td className="watch-actions">
                    <button
                      type="button"
                      className="btn btn-small btn-quiet"
                      aria-pressed={r.enabled}
                      disabled={busy}
                      onClick={() => call(() => api.saveRule({ ...r, enabled: !r.enabled }), `${r.name} is ${r.enabled ? "off" : "on"}`)}
                    >
                      {r.enabled ? "Turn off" : "Turn on"}
                    </button>
                    <button type="button" className="btn btn-small btn-quiet" disabled={busy} onClick={() => (setFormError(null), setDraft(draftOf(r)))}>
                      Edit
                    </button>
                    {removing === r.rule_id ? (
                      <>
                        <button
                          type="button"
                          className="btn btn-small watch-confirm"
                          disabled={busy}
                          onClick={async () => (await call(() => api.deleteRule(r.rule_id), `Deleted ${r.name}`)) && setRemoving(null)}
                        >
                          Delete {r.name}
                        </button>
                        <button type="button" className="btn btn-small btn-quiet" onClick={() => setRemoving(null)}>
                          Keep
                        </button>
                      </>
                    ) : (
                      <button type="button" className="btn btn-small btn-quiet" disabled={busy} onClick={() => setRemoving(r.rule_id)}>
                        Delete
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {rules.data?.length ? <TestRules rules={rules.data} firstCamera={cams.data?.[0]?.camera_id ?? null} /> : null}
    </div>
  );
}
