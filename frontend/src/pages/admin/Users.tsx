import { useCallback, useEffect, useState, type FormEvent } from "react";
import { api, users, type Account } from "../../api";
import { useToast } from "../../motion";
import { useSession } from "../../session";

const ROLES = ["viewer", "operator", "annotator", "adjudicator", "site_admin", "admin"] as const;
const EVERY_SITE = "*";

// Admin is a role over every site and the accounts, so it is offered only for the scope "every site".
function rolesFor(scope: string): readonly string[] {
  return scope === EVERY_SITE ? ROLES : ROLES.filter((r) => r !== "admin");
}

function scopeLabel(scope: string): string {
  return scope === EVERY_SITE ? "every site" : scope;
}

function RoleSummary({ roles }: { roles: Record<string, string[]> }) {
  const entries = Object.entries(roles).filter(([, rs]) => rs.length);
  if (!entries.length) return <span className="muted small">no roles yet</span>;
  return (
    <div className="muted small">
      {entries.map(([scope, rs]) => `${scopeLabel(scope)}: ${rs.join(", ")}`).join("; ")}
    </div>
  );
}

function ScopePicker({ value, sites, onChange }: { value: string; sites: string[]; onChange: (s: string) => void }) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)} aria-label="Site the roles apply to">
      <option value={EVERY_SITE}>Every site</option>
      {sites.map((s) => (
        <option key={s} value={s}>
          {s}
        </option>
      ))}
    </select>
  );
}

function RolePicker({ value, scope, onChange }: { value: string[]; scope: string; onChange: (r: string[]) => void }) {
  return (
    <div className="role-picker">
      {rolesFor(scope).map((r) => (
        <label key={r} className={`chip${value.includes(r) ? " on" : ""}`}>
          <input type="checkbox" checked={value.includes(r)} onChange={(e) => onChange(e.target.checked ? [...value, r] : value.filter((x) => x !== r))} />
          {r}
        </label>
      ))}
    </div>
  );
}

function Row({ a, me, sites, reload }: { a: Account; me: string; sites: string[]; reload: () => void }) {
  const toast = useToast();
  const [scope, setScope] = useState<string>(EVERY_SITE);
  const held = (s: string) => a.roles[s] ?? [];
  const [roles, setRoles] = useState<string[]>(held(EVERY_SITE).length ? held(EVERY_SITE) : a.requested_role ? [a.requested_role] : []);
  const chooseScope = (s: string) => {
    setScope(s);
    setRoles(held(s));
  };
  const [link, setLink] = useState<string | null>(null);
  const run = (p: Promise<unknown>, ok: string) =>
    p.then(() => {
      toast(ok);
      reload();
    }).catch((e) => toast(String(e.message ?? e).replace(/^\d+\s*/, ""), "error"));
  return (
    <tr className={`row-${a.status}`}>
      <td>
        <span className="mono">{a.pseudonym}</span>
        {a.google ? <span className="badge">Google</span> : null}
        {a.email ? <div className="muted small">{a.email}</div> : null}
      </td>
      <td>
        <span className={`status-pill status-${a.status}`}>{a.status}</span>
        {a.status === "pending" && a.requested_role ? <div className="muted small">asks for {a.requested_role}</div> : null}
      </td>
      <td>
        <RoleSummary roles={a.roles} />
        <ScopePicker value={scope} sites={sites} onChange={chooseScope} />
        <RolePicker value={roles} scope={scope} onChange={setRoles} />
      </td>
      <td className="actions">
        <button type="button" className="btn btn-primary" disabled={a.status === "pending" && !roles.length} onClick={() => run(users.setRoles(a.pseudonym, roles, scope), a.status === "pending" ? `${a.pseudonym} approved` : `Roles saved for ${a.pseudonym} on ${scopeLabel(scope)}`)}>
          {a.status === "pending" ? "Approve" : "Save roles"}
        </button>
        {a.status !== "pending" && a.pseudonym !== me ? (
          <button type="button" className="btn" onClick={() => run(users.setStatus(a.pseudonym, a.status === "active" ? "disabled" : "active"), `${a.pseudonym} ${a.status === "active" ? "disabled" : "enabled"}`)}>
            {a.status === "active" ? "Disable" : "Enable"}
          </button>
        ) : null}
        <button
          type="button"
          className="btn btn-quiet"
          onClick={() =>
            users
              .resetLink(a.pseudonym)
              .then((r) => setLink(r.link))
              .catch((e) => toast(String(e.message ?? e), "error"))
          }
        >
          Reset link
        </button>
        {link ? (
          <div className="reset-link">
            <input readOnly value={link} onFocus={(e) => e.target.select()} aria-label="Reset link" />
            <button type="button" className="btn btn-quiet" onClick={() => navigator.clipboard?.writeText(link).then(() => toast("Link copied"))}>
              Copy
            </button>
            <small className="muted">Give it to the person yourself. It works once, for one hour.</small>
          </div>
        ) : null}
      </td>
    </tr>
  );
}

export default function UsersPage() {
  const { session } = useSession();
  const toast = useToast();
  const [list, setList] = useState<Account[] | null>(null);
  const [resets, setResets] = useState<{ pseudonym: string; requested_at: number }[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState({ pseudonym: "", email: "", password: "", site: EVERY_SITE, roles: ["operator"] as string[] });
  const [sites, setSites] = useState<string[]>([]);

  const reload = useCallback(() => {
    users.list().then(setList).catch((e) => setError(String(e.message ?? e)));
    users.resets().then(setResets).catch(() => setResets([]));
    // A server with one site may not list sites; the scope "every site" still works there.
    api.sites().then((l) => setSites(l.map((x) => x.site_id))).catch(() => setSites([]));
  }, []);
  useEffect(reload, [reload]);

  async function create(e: FormEvent) {
    e.preventDefault();
    try {
      await users.create({ ...form, email: form.email || undefined });
      toast(`Account ${form.pseudonym} created`);
      setForm({ pseudonym: "", email: "", password: "", site: EVERY_SITE, roles: ["operator"] });
      reload();
    } catch (err) {
      toast(String((err as Error).message).replace(/^\d+\s*/, ""), "error");
    }
  }

  return (
    <div className="page">
      <header className="page-hero">
        <p className="eyebrow">Administration</p>
        <h1>Users</h1>
        <p className="muted">Approve requests, choose the roles each account holds on every site or on one site, disable accounts and hand out reset links. Every change is logged.</p>
      </header>
      {error ? <p className="form-error">{error}</p> : null}
      {resets.length ? (
        <div className="notice notice-warn">
          Password reset requested by {resets.map((r) => r.pseudonym).join(", ")}. Use Reset link on their row and give them the link.
        </div>
      ) : null}
      {list === null && !error ? <div className="skeleton" /> : null}
      {list ? (
        <table className="table users-table">
          <thead>
            <tr>
              <th>Account</th>
              <th>Status</th>
              <th>Roles</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {list.map((a) => (
              <Row key={`${a.pseudonym}-${a.status}-${JSON.stringify(a.roles)}`} a={a} me={session?.pseudonym ?? ""} sites={sites} reload={reload} />
            ))}
          </tbody>
        </table>
      ) : null}
      <section>
        <h2>Create an account</h2>
        <form className="inline-form" onSubmit={create}>
          <label className="field-block">
            <span>Pseudonym</span>
            <input value={form.pseudonym} onChange={(e) => setForm({ ...form, pseudonym: e.target.value.toLowerCase() })} required />
          </label>
          <label className="field-block">
            <span>Email (optional)</span>
            <input type="email" value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} />
          </label>
          <label className="field-block">
            <span>Temporary password</span>
            <input type="password" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} minLength={10} required />
          </label>
          <div className="field-block">
            <span>Site</span>
            <ScopePicker value={form.site} sites={sites} onChange={(site) => setForm({ ...form, site, roles: form.roles.filter((r) => rolesFor(site).includes(r)) })} />
          </div>
          <div className="field-block">
            <span>Roles</span>
            <RolePicker value={form.roles} scope={form.site} onChange={(roles) => setForm({ ...form, roles })} />
          </div>
          <button type="submit" className="btn btn-primary" disabled={!form.roles.length}>
            Create
          </button>
        </form>
      </section>
    </div>
  );
}
