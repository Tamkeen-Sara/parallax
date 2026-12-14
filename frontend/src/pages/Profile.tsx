import { Link, useNavigate } from "react-router-dom";
import { AREAS } from "../areas";
import { useSession, type Role } from "../session";
import { ThemeSwitch } from "../theme/ThemeSwitch";

// The signed in person's own page: who they are on the platform, their roles, and every screen
// those roles open, and the theme. It reads only the session, so it shows exactly what the server granted.

const ROLE_TEXT: Record<Role, string> = {
  viewer: "Sees the live desk, cases, people and activity of a site, but changes nothing and cannot search by photo.",
  site_admin: "Runs one site: everything an operator, annotator and adjudicator does there, plus its models, evaluation and health. Accounts stay with administrators.",
  operator: "Runs the live desk: the camera wall, alerts by severity, cited cases, person search and the activity log.",
  annotator: "Reviews machine proposals one item at a time, with the mouse or the keyboard, and follows their own progress.",
  adjudicator: "Settles items that two annotators labelled differently, so every label ends with one final answer.",
  admin: "Approves accounts and roles, follows the annotation study, promotes models and watches system health.",
};


export default function ProfilePage() {
  const { session, hasRole, isRole, canAct, signOut } = useSession();
  const navigate = useNavigate();
  if (!session) return null;
  const roles = session.roles as Role[];
  // The same list the rail reads: every area and screen the roles on this site allow.
  const access = { hasRole, isRole, canAct };
  const screens = AREAS.filter((a) => a.allow(access)).flatMap((a) => [
    { to: a.path, label: a.label, text: a.text },
    ...a.screens.filter((sc) => sc.allow(access)).map((sc) => ({ to: sc.path, label: `${a.label}, ${sc.label}`, text: sc.text })),
  ]);
  return (
    <div className="page profile">
      <section className="profile-head panel">
        <span className="avatar profile-avatar" aria-hidden="true">
          {session.pseudonym.slice(0, 2).toUpperCase()}
        </span>
        <div className="profile-id">
          <span className="topbar-label">Signed in as</span>
          <h1 className="mono">{session.pseudonym}</h1>
          <div className="chips">
            {roles.map((r) => (
              <span key={r} className="chip-plain">
                {r}
              </span>
            ))}
          </div>
        </div>
        <button type="button" className="btn" onClick={() => void signOut().then(() => navigate("/signin"))}>
          Sign out
        </button>
      </section>

      <section className="profile-section">
        <h2>Your roles</h2>
        <div className="profile-roles">
          {roles.map((r) => (
            <article key={r} className="panel profile-role">
              <h3>{r}</h3>
              <p className="muted">{ROLE_TEXT[r] ?? "A role assigned by an administrator."}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="profile-section">
        <h2>Notifications</h2>
        <p className="muted small">
          Choose which alert kinds and severities reach you on this site, and see the devices registered for phone push.{" "}
          <Link to="/profile/notifications">Open notifications</Link>
        </p>
      </section>

      <section className="profile-section">
        <h2>Theme</h2>
        <p className="muted small">Sage is the default. The choice is kept in this browser and followed by every open tab.</p>
        <ThemeSwitch />
      </section>

      <section className="profile-section">
        <h2>What you can open</h2>
        <p className="muted small">Roles are assigned by an administrator. Ask one if you need a screen that is not listed here.</p>
        <div className="profile-screens">
          {screens.map((s) => (
            <Link key={s.to} to={s.to} className="panel profile-screen">
              <strong>{s.label}</strong>
              <span className="muted small">{s.text}</span>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
