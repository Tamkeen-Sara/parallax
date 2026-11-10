import { useCallback, useEffect, useState, type FormEvent } from "react";
import { users, type Account } from "../../api";
import { useToast } from "../../motion";
import { useSession } from "../../session";

const ROLES = ["operator", "annotator", "adjudicator", "admin"] as const;

function RolePicker({ value, onChange }: { value: string[]; onChange: (r: string[]) => void }) {
  return (
    <div className="role-picker">
      {ROLES.map((r) => (
        <label key={r} className={`chip${value.includes(r) ? " on" : ""}`}>
          <input type="checkbox" checked={value.includes(r)} onChange={(e) => onChange(e.target.checked ? [...value, r] : value.filter((x) => x !== r))} />
          {r}
        </label>
      ))}
    </div>
  );
}

function Row({ a, me, reload }: { a: Account; me: string; reload: () => void }) {
  const toast = useToast();
  const [roles, setRoles] = useState<string[]>(a.roles.length ? a.roles : a.requested_role ? [a.requested_role] : []);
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
        <RolePicker value={roles} onChange={setRoles} />
      </td>
      <td className="actions">
        <button type="button" className="btn btn-primary" disabled={!roles.length} onClick={() => run(users.setRoles(a.pseudonym, roles), a.status === "pending" ? `${a.pseudonym} approved` : `Roles saved for ${a.pseudonym}`)}>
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
  const [form, setForm] = useState({ pseudonym: "", email: "", password: "", roles: ["operator"] as string[] });

  const reload = useCallback(() => {
    users.list().then(setList).catch((e) => setError(String(e.message ?? e)));
    users.resets().then(setResets).catch(() => setResets([]));
  }, []);
  useEffect(reload, [reload]);

  async function create(e: FormEvent) {
    e.preventDefault();
    try {
      await users.create({ ...form, email: form.email || undefined });
      toast(`Account ${form.pseudonym} created`);
      setForm({ pseudonym: "", email: "", password: "", roles: ["operator"] });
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
        <p className="muted">Approve requests, choose roles, disable accounts and hand out reset links. Every change is logged.</p>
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
              <Row key={`${a.pseudonym}-${a.status}-${a.roles.join()}`} a={a} me={session?.pseudonym ?? ""} reload={reload} />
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
            <span>Roles</span>
            <RolePicker value={form.roles} onChange={(roles) => setForm({ ...form, roles })} />
          </div>
          <button type="submit" className="btn btn-primary" disabled={!form.roles.length}>
            Create
          </button>
        </form>
      </section>
    </div>
  );
}
