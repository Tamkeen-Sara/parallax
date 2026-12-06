import { Link, useNavigate } from "react-router-dom";
import { useSession, type Role } from "../session";

// The signed in person's own page: who they are on the platform, their roles, and every screen
// those roles open. It reads only the session, so it shows exactly what the server granted.

const ROLE_TEXT: Record<Role, string> = {
  viewer: "Sees the live desk, cases, people and activity of a site, but changes nothing and cannot search by photo.",
  site_admin: "Runs one site: everything an operator, annotator and adjudicator does there, plus its models, evaluation and health. Accounts stay with administrators.",
  operator: "Runs the live desk: the camera wall, alerts by severity, cited cases, person search and the activity log.",
  annotator: "Reviews machine proposals one item at a time, with the mouse or the keyboard, and follows their own progress.",
  adjudicator: "Settles items that two annotators labelled differently, so every label ends with one final answer.",
  admin: "Approves accounts and roles, follows the annotation study, promotes models and watches system health.",
};

const SCREENS: { to: string; label: string; text: string; roles: Role[] }[] = [
  { to: "/live", label: "Live", text: "Camera wall and alert queue", roles: ["operator"] },
  { to: "/cases", label: "Cases", text: "Agent cases with cited claims", roles: ["operator"] },
  { to: "/search", label: "Search", text: "Find a person by description", roles: ["operator"] },
  { to: "/ask", label: "Ask the agent", text: "Questions answered with evidence", roles: ["operator"] },
  { to: "/people", label: "People", text: "Pseudonymous identities across cameras", roles: ["operator"] },
  { to: "/activity", label: "Activity", text: "Summaries per camera and window", roles: ["operator"] },
  { to: "/work", label: "My work", text: "Your annotation tasks and progress", roles: ["annotator"] },
  { to: "/review", label: "Review", text: "The focused labelling screen", roles: ["annotator"] },
  { to: "/adjudicate", label: "Adjudicate", text: "Settle items two annotators disagreed on", roles: ["adjudicator"] },
  { to: "/admin/overview", label: "Overview", text: "Approvals and system at a glance", roles: ["admin"] },
  { to: "/admin/users", label: "Users", text: "Accounts, roles and password resets", roles: ["admin"] },
  { to: "/admin/registry", label: "Model registry", text: "Bundles and the promotion gate", roles: ["admin"] },
  { to: "/admin/training", label: "Training results", text: "Runs and their metrics", roles: ["admin"] },
  { to: "/admin/eval", label: "Evaluation", text: "Suites and reports", roles: ["admin"] },
  { to: "/admin/annotation", label: "Annotation study", text: "Agreement and progress", roles: ["admin"] },
  { to: "/admin/system", label: "System health", text: "Pipeline, cameras and log checks", roles: ["admin"] },
];

export default function ProfilePage() {
  const { session, isRole, signOut } = useSession();
  const navigate = useNavigate();
  if (!session) return null;
  const roles = session.roles as Role[];
  // Only the account's own roles open screens here, so an admin sees admin screens and the desk, not another person's queue.
  // A viewer opens the operator's reading screens; asking the agent is a change, so it is left out.
  const reader = ["admin", "site_admin", "viewer"].some((r) => session.roles.includes(r));
  const screens = SCREENS.filter((s) => isRole(...s.roles) || (reader && s.roles.includes("operator") && (s.to !== "/ask" || !isRole("viewer") || isRole("operator"))));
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
