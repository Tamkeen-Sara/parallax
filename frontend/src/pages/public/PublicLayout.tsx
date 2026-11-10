import { useEffect, useRef, useState } from "react";
import { Link, Outlet, useLocation } from "react-router-dom";
import { useSession } from "../../session";
import { ThemeSwitch } from "../../theme/ThemeSwitch";

export function BrandMark({ className = "brand-mark" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <path d="M5 23 L16 8 L27 23" />
      <circle cx="16" cy="20.5" r="2.8" />
    </svg>
  );
}

const PLATFORM = [
  { to: "/#platform", title: "Anomaly detection", text: "Falls, fights and left objects, with a second look before an alert" },
  { to: "/#platform", title: "Re-identification", text: "One pseudonymous id across cameras and days, never from faces" },
  { to: "/#platform", title: "Person search", text: "Describe someone in plain words and get ranked sightings" },
  { to: "/#platform", title: "Reasoning agent", text: "Uncertain cases explained, every sentence citing evidence" },
];

function PlatformMenu() {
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
  return (
    <div className="lp-menu" ref={ref} onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
      <button type="button" className="lp-menu-button" aria-expanded={open} aria-haspopup="true" onClick={() => setOpen((v) => !v)}>
        Platform
        <svg viewBox="0 0 12 12" aria-hidden="true" className={`lp-caret${open ? " up" : ""}`}>
          <path d="M2 4l4 4 4-4" />
        </svg>
      </button>
      {open ? (
        <div className="lp-mega">
          {PLATFORM.map((p) => (
            <Link key={p.title} to={p.to} className="lp-mega-item" onClick={() => setOpen(false)}>
              <strong>{p.title}</strong>
              <span>{p.text}</span>
            </Link>
          ))}
        </div>
      ) : null}
    </div>
  );
}

export default function PublicLayout() {
  const { session, home } = useSession();
  const { pathname, hash } = useLocation();
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);

  const siteRef = useRef<HTMLDivElement>(null);

  // The scroll position is written to two CSS variables, --sy in pixels and --sp from 0 to 1,
  // once per frame. Parallax layers and the progress line read them, so scrolling never
  // re-renders the page.
  useEffect(() => {
    let raf = 0;
    const write = () => {
      raf = 0;
      const y = window.scrollY;
      const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      setScrolled(y > 12);
      siteRef.current?.style.setProperty("--sy", String(Math.round(y)));
      siteRef.current?.style.setProperty("--sp", (Math.min(1, y / max)).toFixed(4));
    };
    const on = () => {
      if (!raf) raf = requestAnimationFrame(write);
    };
    write();
    window.addEventListener("scroll", on, { passive: true });
    window.addEventListener("resize", on);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", on);
      window.removeEventListener("resize", on);
    };
  }, []);
  useEffect(() => {
    setOpen(false);
    if (hash) document.querySelector(hash)?.scrollIntoView?.({ behavior: "smooth" });
    else window.scrollTo?.({ top: 0 });
  }, [pathname, hash]);

  return (
    <div className="site" ref={siteRef}>
      <div className="site-progress" aria-hidden="true" />
      <header className={`site-header${scrolled ? " scrolled" : ""}`}>
        <Link to="/" className="site-brand" aria-label="Parallax home page">
          <BrandMark />
          <span>Parallax</span>
        </Link>
        <button type="button" className="btn btn-quiet site-menu-toggle" aria-expanded={open} aria-controls="site-nav" onClick={() => setOpen((v) => !v)}>
          {open ? "Close" : "Menu"}
        </button>
        <nav id="site-nav" className={`site-nav${open ? " open" : ""}`} aria-label="Site">
          <PlatformMenu />
          <Link to="/#how">How it works</Link>
          <Link to="/#privacy">Privacy</Link>
          <Link to="/#roles">Roles</Link>
          <ThemeSwitch className="site-mode" />
          {session ? (
            <span className="site-account">
              <span className="avatar" aria-hidden="true">
                {session.pseudonym.slice(0, 2).toUpperCase()}
              </span>
              <Link to={home()} className="btn btn-primary">
                Open the console
              </Link>
            </span>
          ) : (
            <span className="site-account">
              <Link to="/signin" className="site-nav-quiet">
                Sign in
              </Link>
              <Link to="/signup" className="btn btn-primary">
                Request access
              </Link>
            </span>
          )}
        </nav>
      </header>
      <main className="site-main">
        <Outlet />
      </main>
      <footer className="site-footer">
        <div className="site-footer-grid">
          <div>
            <Link to="/" className="site-brand">
              <BrandMark />
              <span>Parallax</span>
            </Link>
            <p className="muted">An automated agentic platform for campus surveillance. Final Year Project, BS Data Science, NUST SEECS, MachVis lab.</p>
          </div>
          <div>
            <h4>Platform</h4>
            <Link to="/#platform">Modules</Link>
            <Link to="/#how">How it works</Link>
            <Link to="/#privacy">Privacy</Link>
          </div>
          <div>
            <h4>Account</h4>
            {session ? (
              <Link to={home()}>Open the console</Link>
            ) : (
              <>
                <Link to="/signin">Sign in</Link>
                <Link to="/signup">Request access</Link>
                <Link to="/forgot-password">Forgot password</Link>
              </>
            )}
          </div>
          <div>
            <h4>Commitments</h4>
            <span className="muted">No face recognition</span>
            <span className="muted">Footage stays in the lab</span>
            <span className="muted">Every decision on the record</span>
          </div>
        </div>
        <p className="site-footer-base muted">2026 to 2027, NUST SEECS. Supervised by Dr. Muhammad Moazam Fraz.</p>
      </footer>
    </div>
  );
}
