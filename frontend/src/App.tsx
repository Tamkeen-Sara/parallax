import { useEffect, useState, type ReactNode } from "react";
import { Link, NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { SiteProvider, useSite } from "./cameras";
import { LiveProvider, useLive } from "./useLive";
import { SessionProvider, useSession } from "./session";
import { THEMES, THEME_LABELS, applyTheme, storedTheme, type Theme } from "./theme/tokens";
import { fmtDateTime } from "./util";
import LiveWall from "./pages/LiveWall";
import CasesPage from "./pages/Cases";
import CasePage from "./pages/CasePage";
import EventPage from "./pages/EventPage";
import AskPage from "./pages/Ask";
import SearchPage from "./pages/Search";
import PeoplePage from "./pages/People";
import IdentityPage from "./pages/Identity";
import ActivityPage from "./pages/Activity";
import SignInPage from "./pages/SignIn";
import ReviewPage from "./pages/Review";
import AdminLayout from "./pages/admin/AdminLayout";
import RegistryPage from "./pages/admin/Registry";
import EvalPage from "./pages/admin/Eval";
import TrainingPage from "./pages/admin/Training";
import SystemPage from "./pages/admin/System";
import AnnotationAdminPage from "./pages/admin/Annotation";

// A small line icon set, used only where it saves words.
const icons: Record<string, ReactNode> = {
  live: <path d="M3 5h8v6H3zM13 5h8v6h-8zM3 13h8v6H3zM13 13h8v6h-8z" />,
  cases: <path d="M5 4h10l4 4v12H5zM15 4v4h4M8 12h8M8 16h6" />,
  search: <path d="M10.5 4a6.5 6.5 0 1 1 0 13 6.5 6.5 0 0 1 0-13zM15.5 15.5 20 20" />,
  people: <path d="M9 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM3 20c.6-3.5 3-5.5 6-5.5s5.4 2 6 5.5M16 4.5a3 3 0 0 1 0 6M18 14.5c1.6.7 2.7 2.4 3 5.5" />,
  activity: <path d="M4 6h16M4 12h10M4 18h13" />,
  admin: <path d="M4 7h10M18 7h2M4 17h4M12 17h8M14 4v6M8 14v6" />,
  review: <path d="M5 4h14v16H5zM8 9l2 2 4-4M8 15h8" />,
};

function RailItem({ to, label, icon, end }: { to: string; label: string; icon: string; end?: boolean }) {
  return (
    <NavLink to={to} end={end} className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}>
      <svg viewBox="0 0 24 24" className="nav-icon" aria-hidden="true">
        {icons[icon]}
      </svg>
      <span>{label}</span>
    </NavLink>
  );
}

function Rail() {
  const { hasRole } = useSession();
  return (
    <nav className="sidebar" aria-label="Main">
      <div className="brand">
        <svg viewBox="0 0 32 32" className="brand-mark" aria-hidden="true">
          <path d="M5 23 L16 8 L27 23" />
          <circle cx="16" cy="20.5" r="2.8" />
        </svg>
        <div className="brand-name">Parallax</div>
      </div>
      <div className="nav-group">
        <RailItem to="/" end label="Live" icon="live" />
        <RailItem to="/cases" label="Cases" icon="cases" />
        <RailItem to="/search" label="Search" icon="search" />
        <RailItem to="/people" label="People" icon="people" />
        <RailItem to="/activity" label="Activity" icon="activity" />
        <RailItem to="/admin" label="Admin" icon="admin" />
      </div>
      {hasRole("annotator", "adjudicator") ? (
        <div className="nav-group">
          <div className="nav-group-label">Annotation</div>
          <RailItem to="/review" label="Review" icon="review" />
        </div>
      ) : null}
    </nav>
  );
}

function ThemeSwitch() {
  const [theme, setTheme] = useState<Theme>(storedTheme);
  useEffect(() => applyTheme(theme), [theme]);
  return (
    <label className="topbar-field">
      <span className="topbar-label">Theme</span>
      <select value={theme} onChange={(e) => setTheme(e.target.value as Theme)}>
        {THEMES.map((t) => (
          <option key={t} value={t}>
            {THEME_LABELS[t]}
          </option>
        ))}
      </select>
    </label>
  );
}

function TopBar() {
  const { connected } = useLive();
  const { health, cameras, cameraFilter, setCameraFilter } = useSite();
  const { session, signOut } = useSession();
  const h = health.data;
  const apiUp = !!h && !health.error;
  return (
    <header className="statusbar topbar">
      <label className="topbar-field">
        <span className="topbar-label">Site</span>
        <select value={h?.site ?? ""} disabled aria-label="Site">
          <option value={h?.site ?? ""}>{h?.site ?? "Not connected"}</option>
        </select>
      </label>
      <label className="topbar-field">
        <span className="topbar-label">Camera</span>
        <select value={cameraFilter} onChange={(e) => setCameraFilter(e.target.value)} aria-label="Camera filter">
          <option value="">All cameras</option>
          {(cameras.data ?? []).map((c) => (
            <option key={c.camera_id} value={c.camera_id}>
              {c.name || c.camera_id}
            </option>
          ))}
        </select>
      </label>
      {h?.sim_time ? (
        <div className="status-clock" title="Time in the footage being processed">
          <span className="topbar-label">Footage time</span>
          <span className="num mono">{fmtDateTime(h.sim_time)}</span>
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
      </div>
      <ThemeSwitch />
      <div className="topbar-user">
        {session ? (
          <>
            <span>
              <span className="mono">{session.pseudonym}</span>
              <span className="topbar-label"> {session.roles.join(", ")}</span>
            </span>
            <button type="button" className="btn btn-quiet" onClick={() => void signOut()}>
              Sign out
            </button>
          </>
        ) : (
          <Link to="/signin" className="btn btn-quiet">
            Sign in
          </Link>
        )}
      </div>
    </header>
  );
}

function DisconnectBanner() {
  const { connected, everConnected } = useLive();
  const { pathname } = useLocation();
  if (connected || pathname.startsWith("/review") || pathname.startsWith("/signin")) return null;
  return (
    <div className="banner" role="status">
      {everConnected
        ? "The live feed disconnected. It reconnects by itself; alerts and tracks resume when the server is back."
        : "Connecting to the live feed. Alerts and people in view appear once the backend is running."}
    </div>
  );
}

function NotFound() {
  return (
    <div className="page">
      <h1>Page not found</h1>
      <p className="muted">Use the rail on the left to open a screen.</p>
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
  const { pathname } = useLocation();
  return (
    <SessionProvider>
      <LiveProvider>
        <SiteProvider>
          <div className="shell">
            <Rail />
            <div className="workspace">
              <TopBar />
              <DisconnectBanner />
              <main className="main">
                <ScrollReset pathname={pathname} />
                <ErrorBoundary resetKey={pathname}>
                  <Routes>
                    <Route path="/" element={<LiveWall />} />
                    <Route path="/cases" element={<CasesPage />} />
                    <Route path="/cases/:id" element={<CasePage />} />
                    <Route path="/events/:id" element={<EventPage />} />
                    <Route path="/search" element={<SearchPage />} />
                    <Route path="/ask" element={<AskPage />} />
                    <Route path="/people" element={<PeoplePage />} />
                    <Route path="/people/:gid" element={<IdentityPage />} />
                    <Route path="/activity" element={<ActivityPage />} />
                    <Route path="/signin" element={<SignInPage />} />
                    <Route path="/review" element={<ReviewPage />} />
                    <Route path="/admin" element={<AdminLayout />}>
                      <Route index element={<Navigate to="registry" replace />} />
                      <Route path="registry" element={<RegistryPage />} />
                      <Route path="training" element={<TrainingPage />} />
                      <Route path="eval" element={<EvalPage />} />
                      <Route path="eval/:runId" element={<EvalPage />} />
                      <Route path="annotation" element={<AnnotationAdminPage />} />
                      <Route path="system" element={<SystemPage />} />
                    </Route>
                    <Route path="*" element={<NotFound />} />
                  </Routes>
                </ErrorBoundary>
              </main>
            </div>
          </div>
        </SiteProvider>
      </LiveProvider>
    </SessionProvider>
  );
}
