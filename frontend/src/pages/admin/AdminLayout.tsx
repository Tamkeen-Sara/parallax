import { NavLink, Outlet } from "react-router-dom";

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
  return (
    <div className="admin">
      <nav className="tabs" aria-label="Admin sections">
        {TABS.map((t) => (
          <NavLink key={t.to} to={t.to} className={({ isActive }) => `tab${isActive ? " active" : ""}`}>
            {t.label}
          </NavLink>
        ))}
      </nav>
      <Outlet />
    </div>
  );
}
