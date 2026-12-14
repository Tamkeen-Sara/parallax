import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { annotate, api, users, type Account, type StudySummary } from "../../api";
import { useSite } from "../../cameras";
import { Reveal } from "../../motion";
import { useSession } from "../../session";
import { AreaLanding } from "../AreaLanding";

// The Admin area opens here: what needs a decision now, how the system is doing, and the screens.
export default function OverviewPage() {
  return (
    <AreaLanding area="admin" summary={false}>
      <AdminSummary />
    </AreaLanding>
  );
}

function AdminSummary() {
  const { session } = useSession();
  const { health, cameras } = useSite();
  const [accounts, setAccounts] = useState<Account[] | null>(null);
  const [resets, setResets] = useState<number>(0);
  const [studies, setStudies] = useState<StudySummary[] | null>(null);
  const [registry, setRegistry] = useState<string | null>(null);

  useEffect(() => {
    users.list().then(setAccounts).catch(() => setAccounts([]));
    users.resets().then((r) => setResets(r.length)).catch(() => setResets(0));
    annotate.studies().then(setStudies).catch(() => setStudies([]));
    api
      .registry()
      .then((r: unknown) => {
        // The registry is an object keyed by "module/component", each with its production version.
        const raw = r as Record<string, { production?: string | null }> & { entries?: Record<string, { production?: string | null }> };
        const comps = Object.values(raw.entries ?? raw).filter((v) => v && typeof v === "object");
        setRegistry(`${comps.filter((c) => c.production).length} of ${comps.length}`);
      })
      .catch(() => setRegistry("Registry unreadable"));
  }, []);

  const pending = (accounts ?? []).filter((a) => a.status === "pending");
  const active = (accounts ?? []).filter((a) => a.status === "active");
  const h = health.data;
  const tiles = [
    { label: "Accounts waiting for approval", value: accounts === null ? "..." : String(pending.length), to: "/admin/users", tone: pending.length ? "warn" : "ok" },
    { label: "Password reset requests", value: String(resets), to: "/admin/users", tone: resets ? "warn" : "ok" },
    { label: "Active accounts", value: accounts === null ? "..." : String(active.length), to: "/admin/users", tone: "ok" },
    { label: "Cameras", value: cameras.data ? String(cameras.data.length) : "...", to: "/monitor/live", tone: h?.running ? "ok" : "warn" },
    { label: "Annotation studies", value: studies === null ? "..." : String(studies.length), to: "/label/studies", tone: "ok" },
    { label: "Model components in production", value: registry ?? "...", to: "/admin/models", tone: "ok" },
  ];

  return (
    <div className="admin-summary">
      <p className="muted">
        Signed in as <span className="mono">{session?.pseudonym}</span>. Things that need a decision come first.
      </p>
      <div className="stat-grid">
        {tiles.map((t, i) => (
          <Reveal key={t.label} delay={i * 60}>
            <Link to={t.to} className={`stat stat-${t.tone}`}>
              <span className="stat-value num">{t.value}</span>
              <span className="stat-label">{t.label}</span>
            </Link>
          </Reveal>
        ))}
      </div>
      {pending.length ? (
        <section>
          <h2>Waiting for approval</h2>
          <ul className="plain-list">
            {pending.slice(0, 6).map((a) => (
              <li key={a.pseudonym}>
                <span className="mono">{a.pseudonym}</span> asks for <strong>{a.requested_role ?? "a role"}</strong>
                {a.google ? <span className="muted"> (Google)</span> : null}
              </li>
            ))}
          </ul>
          <Link to="/admin/users" className="btn btn-primary">
            Review accounts
          </Link>
        </section>
      ) : null}
      <section>
        <h2>System</h2>
        <p className="muted">
          {h
            ? `${h.site}: ${h.cameras} cameras, ${h.running ? "pipeline running" : h.finished ? "footage finished" : "pipeline paused"}.`
            : "The pipeline is not reporting. Check that the server is running."}{" "}
          <Link to="/admin/system">System health</Link>
        </p>
      </section>
    </div>
  );
}
