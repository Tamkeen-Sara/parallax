import { Fragment, useEffect, useRef, useState, type ReactNode } from "react";
import { Link, NavLink, Navigate, Outlet, useLocation, useNavigate } from "react-router-dom";
import { api, currentSite, setCurrentSite, type SiteInfo } from "./api";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { SiteProvider, useSite } from "./cameras";
import { LiveProvider, useLive } from "./useLive";
import { useSession, type Role } from "./session";
import { AREAS, areaOf, type Area } from "./areas";
import { fmtDateTime, zoneLabel } from "./util";
import { BrandMark } from "./pages/public/PublicLayout";

// The signed in console: a rail with the five areas the account's roles allow on this site, each
// expanding to its screens when open, and a header with the site, the camera filter, the footage
// time and the account menu (docs/mvp/IA.md).

const icons: Record<Area["key"], ReactNode> = {
  monitor: <path d="M3 5h8v6H3zM13 5h8v6h-8zM3 13h8v6H3zM13 13h8v6h-8z" />,
  investigate: <path d="M10.5 4a6.5 6.5 0 1 1 0 13 6.5 6.5 0 0 1 0-13zM15.5 15.5 20 20" />,
  insights: <path d="M4 20V10M10 20V4M16 20v-7M22 20H2" />,
  label: <path d="M5 4h14v16H5zM8 9l2 2 4-4M8 15h8" />,
  admin: <path d="M4 7h10M18 7h2M4 17h4M12 17h8M14 4v6M8 14v6" />,
};

/** The open alert count beside Monitor, kept current from the live feed. */
function useOpenAlerts(enabled: boolean): number | null {
  const [n, setN] = useState<number | null>(null);
  const { pathname } = useLocation();
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    api
      .events({ status: "open", limit: 200 })
      .then((list) => live && setN(list.length))
      .catch(() => live && setN(null));
    return () => {
      live = false;
    };
  }, [enabled, pathname]);
  return n;
}

function Rail() {
  const { hasRole, isRole, canAct } = useSession();
  const access = { hasRole, isRole, canAct };
  const { pathname } = useLocation();
  const current = areaOf(pathname);
  const areas = AREAS.filter((a) => a.allow(access));
  const openAlerts = useOpenAlerts(areas.some((a) => a.key === "monitor"));
  const site = useSiteNote();
  return (
    <nav className="sidebar rail" aria-label="Areas">
      <Link to="/" className="brand" aria-label="Parallax home page" title="Parallax home page">
        <BrandMark />
        <div className="brand-name">Parallax</div>
      </Link>
      {areas.map((a) => {
        const open = current?.key === a.key;
        const screens = a.screens.filter((sc) => sc.allow(access));
        return (
          <div key={a.key} className={`rail-area${open ? " open" : ""}`}>
            <NavLink to={a.path} end className={() => `rail-area-link${open ? " active" : ""}`} aria-current={open ? "page" : undefined}>
              <svg viewBox="0 0 24 24" className="nav-icon" aria-hidden="true">
                {icons[a.key]}
              </svg>
              <span>{a.label}</span>
              {a.key === "monitor" && openAlerts ? (
                <span className="rail-badge num" title={`${openAlerts} open alerts`}>
                  {openAlerts >= 200 ? "200+" : openAlerts}
                </span>
              ) : null}
            </NavLink>
            {open && screens.length ? (
              <div className="rail-screens">
                {screens.map((sc) => (
                  <Fragment key={sc.path}>
                    {sc.group ? <span className="rail-group">{sc.group}</span> : null}
                    <NavLink to={sc.path} className={({ isActive }) => `rail-screen${isActive ? " active" : ""}`}>
                      {sc.label}
                    </NavLink>
                  </Fragment>
                ))}
              </div>
            ) : null}
          </div>
        );
      })}
      {site ? <p className="rail-note">{site}</p> : null}
    </nav>
  );
}

/** One line at the foot of the rail about the site this tab works on, from the server. */
function useSiteNote(): string | null {
  const [note, setNote] = useState<string | null>(null);
  useEffect(() => {
    api
      .sites()
      .then((list) => {
        const s = list.find((x) => x.site_id === currentSite()) ?? list.find((x) => x.home) ?? list[0];
        if (!s) return setNote(null);
        setNote(`Site ${s.site_id}, ${s.data_class === "campus" ? "campus data" : "public data"}, ${s.cameras} cameras.`);
      })
      .catch(() => setNote(null));
  }, []);
  return note;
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
  // With no site chosen in this tab, the server serves the account's home site.
  const shown = current ?? list.find((x) => x.home)?.site_id ?? list[0]?.site_id ?? null;
  return (
    <label className="topbar-field">
      <span className="topbar-label">Site</span>
      <select
        value={shown ?? ""}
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

function SiteFeedFields() {
  const { health, cameras, cameraFilter, setCameraFilter } = useSite();
  const h = health.data;
  return (
    <>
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
          <span className="topbar-label">{h.running ? "Footage" : h.finished ? "Footage ended" : "Paused at"}</span>
          <span className="num mono">{fmtDateTime(h.sim_time)}</span>
          {zoneLabel(h.sim_time) ? (
            <span className="topbar-zone" title={`Every footage time is shown in the site's own time zone (${h.timezone}), the time its cameras recorded.`}>
              {zoneLabel(h.sim_time)}
            </span>
          ) : null}
        </div>
      ) : null}
    </>
  );
}

/** Whether the pipeline runs and the live feed is connected; shown on the Monitor area. */
export function PipelineStatus() {
  const { connected } = useLive();
  const { health } = useSite();
  const h = health.data;
  const apiUp = !!h && !health.error;
  return (
    <div className="status-lights" role="status">
      <span className={`light ${apiUp ? (h?.running ? "on" : "idle") : "off"}`}>
        <span className="light-dot" aria-hidden="true" />
        {apiUp ? (h?.running ? "Pipeline running" : h?.finished ? "Footage finished" : "Pipeline paused") : "API offline"}
      </span>
      <span className={`light ${connected ? "on" : "off"}`}>
        <span className="light-dot" aria-hidden="true" />
        {connected ? "Live feed" : "Live feed down"}
      </span>
    </div>
  );
}

const FEED_AREAS = ["monitor", "investigate", "insights"];
const onFeedArea = (pathname: string) => FEED_AREAS.includes(areaOf(pathname)?.key ?? "");

function TopBar() {
  const { hasRole } = useSession();
  return (
    <header className="statusbar topbar">
      <SitePicker current={currentSite()} />
      {hasRole("operator") ? <SiteFeedFields /> : null}
      <div className="topbar-end">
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
        {hasRole("operator") && onFeedArea(pathname) ? <DisconnectBanner /> : null}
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
