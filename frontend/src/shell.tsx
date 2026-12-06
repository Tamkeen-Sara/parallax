import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { Link, NavLink, Navigate, Outlet, useLocation, useNavigate } from "react-router-dom";
import { api, currentSite, setCurrentSite, type SiteInfo } from "./api";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { SiteProvider, useSite } from "./cameras";
import { LiveProvider, useLive } from "./useLive";
import { useSession, type Role } from "./session";
import { ThemeSwitch } from "./theme/ThemeSwitch";
import { fmtDateTime } from "./util";
import { BrandMark } from "./pages/public/PublicLayout";

// The signed in console. What appears depends on the role: operators get the live desk,
// annotators their work and the review screen, administrators everything plus Admin.

const icons: Record<string, ReactNode> = {
  live: <path d="M3 5h8v6H3zM13 5h8v6h-8zM3 13h8v6H3zM13 13h8v6h-8z" />,
  cases: <path d="M5 4h10l4 4v12H5zM15 4v4h4M8 12h8M8 16h6" />,
  search: <path d="M10.5 4a6.5 6.5 0 1 1 0 13 6.5 6.5 0 0 1 0-13zM15.5 15.5 20 20" />,
  people: <path d="M9 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM3 20c.6-3.5 3-5.5 6-5.5s5.4 2 6 5.5M16 4.5a3 3 0 0 1 0 6M18 14.5c1.6.7 2.7 2.4 3 5.5" />,
  activity: <path d="M4 6h16M4 12h10M4 18h13" />,
  admin: <path d="M4 7h10M18 7h2M4 17h4M12 17h8M14 4v6M8 14v6" />,
  review: <path d="M5 4h14v16H5zM8 9l2 2 4-4M8 15h8" />,
  work: <path d="M4 6h16v13H4zM9 6V4h6v2M4 11h16" />,
  overview: <path d="M4 13h6v7H4zM14 4h6v16h-6zM4 4h6v5H4z" />,
};

function RailItem({ to, label, icon }: { to: string; label: string; icon: string }) {
  return (
    <NavLink to={to} className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}>
      <svg viewBox="0 0 24 24" className="nav-icon" aria-hidden="true">
        {icons[icon]}
      </svg>
      <span>{label}</span>
    </NavLink>
  );
}

function Rail() {
  const { hasRole, isRole } = useSession();
  // Admins may open every desk screen, but annotation work is for people who are assigned items.
  const operator = hasRole("operator");
  const annotator = isRole("annotator");
  const adjudicator = isRole("adjudicator");
  const { pathname } = useLocation();
  const navRef = useRef<HTMLElement>(null);
  // A highlight that glides to the item under the pointer and returns to the current page.
  const [glide, setGlide] = useState<{ top: number; height: number } | null>(null);
  const place = (el: Element | null | undefined) => {
    const nav = navRef.current;
    if (!(el instanceof HTMLElement) || !nav) return setGlide(null);
    const top = el.getBoundingClientRect().top - nav.getBoundingClientRect().top + nav.scrollTop;
    setGlide({ top, height: el.offsetHeight });
  };
  const active = () => navRef.current?.querySelector(".nav-item.active");
  useLayoutEffect(() => place(active()), [pathname]);
  return (
    <nav
      className="sidebar"
      aria-label="Main"
      ref={navRef}
      onMouseOver={(e) => {
        const item = (e.target as HTMLElement).closest(".nav-item");
        if (item) place(item);
      }}
      onMouseLeave={() => place(active())}
    >
      <span
        className="nav-glide"
        aria-hidden="true"
        style={glide ? { transform: `translateY(${glide.top}px)`, height: glide.height, opacity: 1 } : { opacity: 0 }}
      />
      <Link to="/" className="brand" aria-label="Parallax home page" title="Parallax home page">
        <BrandMark />
        <div className="brand-name">Parallax</div>
      </Link>
      {operator ? (
        <div className="nav-group">
          <div className="nav-group-label">Desk</div>
          <RailItem to="/live" label="Live" icon="live" />
          <RailItem to="/cases" label="Cases" icon="cases" />
          <RailItem to="/search" label="Search" icon="search" />
          <RailItem to="/people" label="People" icon="people" />
          <RailItem to="/activity" label="Activity" icon="activity" />
        </div>
      ) : null}
      {annotator || adjudicator ? (
        <div className="nav-group">
          <div className="nav-group-label">Annotation</div>
          {annotator ? <RailItem to="/work" label="My work" icon="work" /> : null}
          {annotator ? <RailItem to="/review" label="Review" icon="review" /> : null}
          {adjudicator ? <RailItem to="/adjudicate" label="Adjudicate" icon="review" /> : null}
        </div>
      ) : null}
      {hasRole("admin") ? (
        <div className="nav-group">
          <div className="nav-group-label">Administration</div>
          <RailItem to="/admin/overview" label="Overview" icon="overview" />
          {isRole("admin") ? <RailItem to="/admin/users" label="Users" icon="people" /> : null}
          <RailItem to="/admin/registry" label="Models" icon="admin" />
          <RailItem to="/admin/annotation" label="Annotation" icon="review" />
          <RailItem to="/admin/system" label="System" icon="activity" />
        </div>
      ) : null}
    </nav>
  );
}

function UserMenu() {
  const { session, signOut } = useSession();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && setOpen(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", esc);
    };
  }, []);
  if (!session) return null;
  return (
    <div className="user-menu" ref={ref}>
      <button type="button" className="user-button" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        <span className="avatar" aria-hidden="true">
          {session.pseudonym.slice(0, 2).toUpperCase()}
        </span>
        <span className="user-text">
          <span className="mono">{session.pseudonym}</span>
          <span className="topbar-label">{session.roles.join(", ")}</span>
        </span>
      </button>
      {open ? (
        <div className="menu" role="menu">
          <Link role="menuitem" to="/profile" onClick={() => setOpen(false)}>
            Profile and access
          </Link>
          <button
            role="menuitem"
            type="button"
            onClick={() => {
              setOpen(false);
              void signOut().then(() => navigate("/signin"));
            }}
          >
            Sign out
          </button>
        </div>
      ) : null}
    </div>
  );
}

// The sites this server holds that the account has a role on. Switching reloads the page, so every
// screen, the roles shown and the live feed move to the new site together.
function SitePicker({ current }: { current: string | null }) {
  const [sites, setSites] = useState<SiteInfo[] | null>(null);
  useEffect(() => {
    api
      .sites()
      .then((list) => {
        setSites(list);
        const chosen = currentSite();
        if (chosen && !list.some((x) => x.site_id === chosen)) setCurrentSite(null);
      })
      .catch(() => setSites(null));
  }, []);
  const list = sites ?? (current ? [{ site_id: current } as SiteInfo] : []);
  return (
    <label className="topbar-field">
      <span className="topbar-label">Site</span>
      <select
        value={current ?? ""}
        disabled={list.length < 2}
        aria-label="Site"
        onChange={(e) => {
          setCurrentSite(e.target.value);
          window.location.reload();
        }}
      >
        {list.length ? list.map((x) => <option key={x.site_id} value={x.site_id}>{x.site_id}</option>) : <option value="">Not connected</option>}
      </select>
    </label>
  );
}

function DeskStatus() {
  const { connected } = useLive();
  const { health, cameras, cameraFilter, setCameraFilter } = useSite();
  const h = health.data;
  const apiUp = !!h && !health.error;
  return (
    <>
      <SitePicker current={h?.site ?? null} />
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
        <div
          className={`status-clock${h.running ? " ticking" : ""}`}
          title={
            h.running
              ? "The moment in the recorded footage the pipeline is processing now. It is not the wall clock."
              : "The pipeline is not processing footage, so this is the last moment it reached in the recordings."
          }
        >
          <span className="topbar-label">{h.running ? "Footage time" : h.finished ? "Footage ended" : "Paused at"}</span>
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
    </>
  );
}

const DESK_PATHS = ["/live", "/cases", "/events", "/search", "/ask", "/people", "/activity"];
const onDesk = (pathname: string) => DESK_PATHS.some((p) => pathname === p || pathname.startsWith(`${p}/`));

function areaLabel(pathname: string): string {
  if (pathname.startsWith("/admin")) return "Administration";
  if (pathname.startsWith("/profile")) return "Your account";
  return "Annotation workspace";
}

function TopBar() {
  const { hasRole } = useSession();
  const { pathname } = useLocation();
  return (
    <header className="statusbar topbar">
      {hasRole("operator") && onDesk(pathname) ? <DeskStatus /> : <span className="topbar-label">{areaLabel(pathname)}</span>}
      <div className="topbar-end">
        <ThemeSwitch />
        <UserMenu />
      </div>
    </header>
  );
}

function DisconnectBanner() {
  const { connected, everConnected } = useLive();
  if (connected) return null;
  return (
    <div className="banner" role="status">
      {everConnected
        ? "The live feed disconnected. It reconnects by itself; alerts and tracks resume when the server is back."
        : "Connecting to the live feed. Alerts and people in view appear once the backend is running."}
    </div>
  );
}

// A stand-in model is allowed only when the site names it, and then the whole app says so.
function StandInBanner() {
  const { health } = useSite();
  const list = health.data?.standins ?? [];
  if (list.length === 0) return null;
  return (
    <div className="banner" role="note">
      Stand-in models in use on this site: {list.map((s) => s.what).join("; ")}. Results from them are not model results.
    </div>
  );
}

function Frame() {
  const { pathname } = useLocation();
  const { hasRole } = useSession();
  useEffect(() => {
    const main = document.querySelector(".main") as HTMLElement | null;
    main?.scrollTo?.({ top: 0 });
  }, [pathname]);
  return (
    <div className="shell">
      <Rail />
      <div className="workspace">
        <TopBar />
        {hasRole("operator") ? <StandInBanner /> : null}
        {hasRole("operator") && onDesk(pathname) ? <DisconnectBanner /> : null}
        <main className="main">
          <ErrorBoundary resetKey={pathname}>
            <div className="page-enter" key={pathname}>
              <Outlet />
            </div>
          </ErrorBoundary>
        </main>
      </div>
    </div>
  );
}

export function AppShell() {
  const { session, checking, hasRole } = useSession();
  const { pathname } = useLocation();
  if (checking) return <div className="boot">Checking your session</div>;
  if (!session) return <Navigate to={`/signin?next=${encodeURIComponent(pathname)}`} replace />;
  // Live connections are opened only for people allowed to see the desk.
  return hasRole("operator") ? (
    <LiveProvider>
      <SiteProvider>
        <Frame />
      </SiteProvider>
    </LiveProvider>
  ) : (
    <Frame />
  );
}

/** ``accounts`` screens need an administrator of every site; ``act`` screens change things, so a
 *  viewer may not open them. */
export function RequireRole({ roles, children, accounts = false, act = false }: { roles: Role[]; children: ReactNode; accounts?: boolean; act?: boolean }) {
  const { hasRole, isRole, canAct, home } = useSession();
  const allowed = accounts ? isRole("admin") : hasRole(...roles) && (!act || canAct);
  if (allowed) return <>{children}</>;
  return (
    <div className="page narrow">
      <h1>Not part of your role</h1>
      <p className="muted">
        This screen is for {accounts ? "administrators of every site" : act ? `${roles.join(" or ")} accounts that may make changes` : `${roles.join(" or ")} accounts`} on
        this site. An administrator can change your role.
      </p>
      <Link to={home()} className="btn">
        Go to your home screen
      </Link>
    </div>
  );
}
