import { useMemo, useState } from "react";
import { api, type AuditGroup, type AuditRecord } from "../../api";
import { Bar } from "../../components/charts";
import { AsyncBlock, Empty, PageHeader } from "../../components/ui";
import { useAsync } from "../../util";

// Admin, audit log (/admin/audit): what people did on this site, read from the hash-chained event
// log: sign ins, account and role changes, alert decisions and rule changes, corrections, watchlist
// changes and notification choices. Newest first, filtered by kind and searchable. Read only: the
// log cannot be edited, and System shows whether its chain is intact.

const GROUPS: Record<AuditGroup, string> = {
  sign_in: "Sign ins",
  accounts: "Accounts and roles",
  alerts: "Alerts and rules",
  corrections: "Corrections",
  watchlist: "Watchlist",
  notifications: "Notifications",
};

const KINDS: Record<string, string> = {
  "auth.sign_in": "Signed in",
  "auth.sign_in_failed": "Sign in refused",
  "auth.sign_out": "Signed out",
  session_end: "Session ended",
  "auth.user_created": "Created an account",
  "auth.sign_up": "Asked for an account",
  "auth.approved": "Set roles",
  "auth.status": "Changed account status",
  "auth.reset_issued": "Issued a password reset",
  "auth.reset_requested": "Asked for a password reset",
  "auth.password_reset": "Reset a password",
  alert_acknowledged: "Acknowledged an alert",
  alert_resolved: "Resolved an alert",
  alert_false_alarm: "Marked an alert a false alarm",
  alert_feedback: "Sent alert feedback to the module",
  alert_rule_saved: "Saved an alert rule",
  alert_rule_deleted: "Deleted an alert rule",
  alert_test_signal: "Sent a test signal",
  operator_correction: "Corrected a decision",
  watchlist_added: "Added to the watchlist",
  watchlist_changed: "Changed a watchlist entry",
  watchlist_removed: "Removed from the watchlist",
  push_token_registered: "Registered a device for push",
  push_token_removed: "Removed a push device",
  notify_pref_saved: "Chose which alerts to receive",
};

/** The details of one record in a line: plain values only, nested ones as short JSON. */
function details(r: AuditRecord): string {
  return Object.entries(r.payload)
    .filter(([, v]) => v !== null && v !== undefined && v !== "")
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${typeof v === "object" ? JSON.stringify(v) : String(v)}`)
    .join("; ");
}

/** When it happened, in the viewer's own time zone: these are actions, not footage times. */
function when(ts: number): string {
  return new Date(ts * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

const KIND_RANK_SHOWN = 7;

/** Counts by kind, largest first, with anything past the top few folded into "Other". */
export function byKind(records: AuditRecord[]): { label: string; count: number }[] {
  const counts = new Map<string, number>();
  for (const r of records) counts.set(r.kind, (counts.get(r.kind) ?? 0) + 1);
  const ranked = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const shown = ranked.slice(0, KIND_RANK_SHOWN).map(([k, n]) => ({ label: KINDS[k] ?? k, count: n }));
  const rest = ranked.slice(KIND_RANK_SHOWN).reduce((n, [, c]) => n + c, 0);
  return rest > 0 ? [...shown, { label: "Other", count: rest }] : shown;
}

/** A glance at what kind of thing people did, before the row-by-row detail below. */
function KindBreakdown({ records }: { records: AuditRecord[] }) {
  const rows = useMemo(() => byKind(records), [records]);
  const max = rows[0]?.count ?? 0;
  if (rows.length === 0) return null;
  return (
    <div className="audit-breakdown" aria-label="Records by kind, in this filtered page">
      <ol>
        {rows.map((r) => (
          <li key={r.label}>
            <span className="audit-breakdown-label small">{r.label}</span>
            <Bar value={r.count} max={max} label={`${r.label}: ${r.count}`} />
            <span className="num small">{r.count}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

export default function AuditPage() {
  const [group, setGroup] = useState<AuditGroup | "">("");
  const [typed, setTyped] = useState("");
  const [q, setQ] = useState("");
  const state = useAsync(() => api.audit({ group: group || undefined, q: q || undefined, limit: 300 }), [group, q]);
  return (
    <div className="page">
      <PageHeader
        title="Audit log"
        sub="What people did on this site, from the tamper-evident event log: sign ins, roles, alert decisions, corrections and watchlist changes. Read only."
      />
      <form
        className="panel audit-filters"
        aria-label="Filter the audit log"
        onSubmit={(e) => {
          e.preventDefault();
          setQ(typed.trim());
        }}
      >
        <label>
          Kind{" "}
          <select value={group} onChange={(e) => setGroup(e.target.value as AuditGroup | "")}>
            <option value="">Every kind</option>
            {(Object.keys(GROUPS) as AuditGroup[]).map((g) => (
              <option key={g} value={g}>
                {GROUPS[g]}
              </option>
            ))}
          </select>
        </label>
        <label>
          Search{" "}
          <input type="search" value={typed} placeholder="A pseudonym, an alert id, a word" onChange={(e) => setTyped(e.target.value)} />
        </label>
        <button type="submit" className="btn">
          Search
        </button>
      </form>
      <AsyncBlock
        state={state}
        isEmpty={(d) => d.records.length === 0}
        empty={
          <Empty title={q || group ? "Nothing matches this filter." : "No one has acted on this site yet."}>
            Sign ins, role changes, alert decisions, corrections and watchlist changes appear here as they happen.
          </Empty>
        }
      >
        {(d) => (
          <section className="panel" aria-label="Audit records">
            <div className="admin-stats">
              <div className="admin-stat">
                <span className="admin-stat-value num">{d.total}</span>
                <span className="admin-stat-label">{group || q ? "Matching this filter" : "Total records"}</span>
              </div>
              {d.records.length < d.total ? (
                <div className="admin-stat tone-warn">
                  <span className="admin-stat-value num">{d.records.length}</span>
                  <span className="admin-stat-label">Shown, newest first</span>
                </div>
              ) : null}
              <div className="admin-stat">
                <span className="admin-stat-value num">{byKind(d.records).length}</span>
                <span className="admin-stat-label">Distinct kinds, this page</span>
              </div>
            </div>
            <KindBreakdown records={d.records} />
            <div className="table-wrap">
              <table className="table audit-table">
                <thead>
                  <tr>
                    <th>When</th>
                    <th>Who</th>
                    <th>What</th>
                    <th>Details</th>
                    <th className="num">Log entry</th>
                  </tr>
                </thead>
                <tbody>
                  {d.records.map((r) => (
                    <tr key={r.seq}>
                      <td className="nowrap">{when(r.ts)}</td>
                      <td className="mono">{r.actor}</td>
                      <td>{KINDS[r.kind] ?? r.kind}</td>
                      <td className="small audit-details">{details(r)}</td>
                      <td className="num mono">{r.seq}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </AsyncBlock>
    </div>
  );
}
