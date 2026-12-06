import { NavLink, Outlet } from "react-router-dom";
import { useSession } from "../../session";

const TABS = [
  { to: "overview", label: "Overview" },
  { to: "users", label: "Users" },
  { to: "registry", label: "Model registry" },
  { to: "training", label: "Training results" },
  { to: "eval", label: "Evaluation" },
  { to: "annotation", label: "Annotation study" },
  { to: "pipeline", label: "Pipeline tools" },
  { to: "attire", label: "Attire analysis" },
  { to: "system", label: "System health" },
];

export default function AdminLayout() {
  // Account management is for administrators of every site; a site admin sees the other tabs.
  const { isRole } = useSession();
  const tabs = TABS.filter((t) => t.to !== "users" || isRole("admin"));
  return (
    <div className="admin">
      <nav className="tabs" aria-label="Admin sections">
        {tabs.map((t) => (
          <NavLink key={t.to} to={t.to} className={({ isActive }) => `tab${isActive ? " active" : ""}`}>
            {t.label}
          </NavLink>
        ))}
      </nav>
      <Outlet />
    </div>
  );
}
