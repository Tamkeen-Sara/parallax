import { useEffect, useState, type ReactNode } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { SiteProvider, useSite } from "./cameras";
import { LiveProvider, useLive } from "./useLive";
import { fmtDateTime, fmtDuration } from "./util";
import LiveWall from "./pages/LiveWall";
import CasesPage from "./pages/Cases";
import CasePage from "./pages/CasePage";
import EventPage from "./pages/EventPage";
import AskPage from "./pages/Ask";
import SearchPage from "./pages/Search";
import PeoplePage from "./pages/People";
import IdentityPage from "./pages/Identity";
import ActivityPage from "./pages/Activity";
import RegistryPage from "./pages/admin/Registry";
import EvalPage from "./pages/admin/Eval";
import TrainingPage from "./pages/admin/Training";
import SystemPage from "./pages/admin/System";

type Theme = "dark" | "light";

function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() => (document.documentElement.dataset.theme === "light" ? "light" : "dark"));
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("parallax-theme", theme);
    } catch {
      // Storage may be blocked; the theme still applies for this visit.
    }
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "dark" ? "light" : "dark"))];
}

const icons: Record<string, ReactNode> = {
  live: <path d="M3 5h8v6H3zM13 5h8v6h-8zM3 13h8v6H3zM13 13h8v6h-8z" />,
  cases: <path d="M5 4h10l4 4v12H5zM15 4v4h4M8 12h8M8 16h6" />,
  ask: <path d="M4 5h16v11H9l-5 4zM9 10h6" />,
  search: <path d="M10.5 4a6.5 6.5 0 1 1 0 13 6.5 6.5 0 0 1 0-13zM15.5 15.5 20 20" />,
  people: <path d="M9 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM3 20c.6-3.5 3-5.5 6-5.5s5.4 2 6 5.5M16 4.5a3 3 0 0 1 0 6M18 14.5c1.6.7 2.7 2.4 3 5.5" />,
  activity: <path d="M4 6h16M4 12h10M4 18h13" />,
  registry: <path d="M4 7l8-4 8 4-8 4zM4 12l8 4 8-4M4 17l8 4 8-4" />,
  eval: <path d="M5 4h14v16H5zM8 9l2 2 4-4M8 15h8" />,
  system: <path d="M4 18l4-6 4 3 4-8 4 5M4 21h16" />,
};

function NavItem({ to, label, icon, end }: { to: string; label: string; icon: string; end?: boolean }) {
  return (
    <NavLink to={to} end={end} className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}>
      <svg viewBox="0 0 24 24" className="nav-icon" aria-hidden="true">
        {icons[icon]}
      </svg>
      <span>{label}</span>
    </NavLink>
  );
}

function Sidebar() {
  return (
    <nav className="sidebar" aria-label="Main">
      <div className="brand">
        <svg viewBox="0 0 32 32" className="brand-mark" aria-hidden="true">
          <path d="M5 23 L16 8 L27 23" />
          <circle cx="16" cy="20.5" r="2.8" />
        </svg>
        <div>
          <div className="brand-name">Parallax</div>
          <div className="brand-sub">Campus security console</div>
        </div>
      </div>
      <div className="nav-group">
        <div className="nav-group-label">Operator</div>
        <NavItem to="/" end label="Live wall" icon="live" />
        <NavItem to="/cases" label="Cases" icon="cases" />
        <NavItem to="/ask" label="Ask" icon="ask" />
        <NavItem to="/search" label="Search" icon="search" />
        <NavItem to="/people" label="People" icon="people" />
        <NavItem to="/activity" label="Activity log" icon="activity" />
      </div>
      <div className="nav-group">
        <div className="nav-group-label">Admin</div>
        <NavItem to="/admin/registry" label="Model registry" icon="registry" />
        <NavItem to="/admin/training" label="Training results" icon="eval" />
        {/* Live evaluation is hidden for now; the page still works at /admin/eval. */}
        {/* <NavItem to="/admin/eval" label="Evaluation" icon="eval" /> */}
        <NavItem to="/admin/system" label="System" icon="system" />
      </div>
    </nav>
  );
}

function StatusBar({ theme, toggleTheme }: { theme: Theme; toggleTheme: () => void }) {
  const { connected } = useLive();
  const { health } = useSite();
  const h = health.data;
  const apiUp = !!h && !health.error;
  return (
    <div className="statusbar">
      <div className="status-site">
        <span className="status-site-name">{h?.site ? h.site : "Site not connected"}</span>
        {h ? (
          <span className="muted">
            {h.cameras} {h.cameras === 1 ? "camera" : "cameras"}, up {fmtDuration(h.uptime_s)}
          </span>
        ) : null}
      </div>
      {h?.sim_time ? (
        <div className="status-clock" title="Time in the footage being processed">
          <span className="muted">Footage time</span>
          <span className="num">{fmtDateTime(h.sim_time)}</span>
        </div>
      ) : null}
      <div className="status-lights">
        <span className={`light ${apiUp ? (h?.running ? "on" : "idle") : "off"}`}>
          <span className="light-dot" aria-hidden="true" />
          {apiUp ? (h?.running ? "Pipeline running" : h?.finished ? "Footage finished" : "Pipeline paused") : "API offline"}
        </span>
        <span className={`light ${connected ? "on" : "off"}`}>
          <span className="light-dot" aria-hidden="true" />
          {connected ? "Live feed" : "Live feed down"}
        </span>
        <button type="button" className="btn btn-quiet theme-toggle" onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
          {theme === "dark" ? "Light theme" : "Dark theme"}
        </button>
      </div>
    </div>
  );
}

function DisconnectBanner() {
  const { connected, everConnected } = useLive();
  if (connected) return null;
  return (
    <div className="banner" role="status">
      {everConnected
        ? "The live feed disconnected. Reconnecting automatically; alerts and tracks will resume when the server is back."
        : "Connecting to the live feed at /ws. Alerts and people in view appear once the backend is running."}
    </div>
  );
}

function NotFound() {
  return (
    <div className="page">
      <h1>Page not found</h1>
      <p className="muted">Use the sidebar to open a screen.</p>
    </div>
  );
}

function ScrollReset({ pathname }: { pathname: string }) {
  useEffect(() => {
    document.querySelector(".main")?.scrollTo({ top: 0 });
  }, [pathname]);
  return null;
}

export default function App() {
  const [theme, toggleTheme] = useTheme();
  const { pathname } = useLocation();
  return (
    <LiveProvider>
      <SiteProvider>
        <div className="shell">
          <Sidebar />
          <div className="workspace">
            <StatusBar theme={theme} toggleTheme={toggleTheme} />
            <DisconnectBanner />
            <main className="main">
              <ScrollReset pathname={pathname} />
              <ErrorBoundary resetKey={pathname}>
              <Routes>
                <Route path="/" element={<LiveWall />} />
                <Route path="/cases" element={<CasesPage />} />
                <Route path="/cases/:id" element={<CasePage />} />
                <Route path="/events/:id" element={<EventPage />} />
                <Route path="/ask" element={<AskPage />} />
                <Route path="/search" element={<SearchPage />} />
                <Route path="/people" element={<PeoplePage />} />
                <Route path="/people/:gid" element={<IdentityPage />} />
                <Route path="/activity" element={<ActivityPage />} />
                <Route path="/admin/registry" element={<RegistryPage />} />
                <Route path="/admin/training" element={<TrainingPage />} />
          <Route path="/admin/eval" element={<EvalPage />} />
                <Route path="/admin/eval/:runId" element={<EvalPage />} />
                <Route path="/admin/system" element={<SystemPage />} />
                <Route path="*" element={<NotFound />} />
              </Routes>
              </ErrorBoundary>
            </main>
          </div>
        </div>
      </SiteProvider>
    </LiveProvider>
  );
}
