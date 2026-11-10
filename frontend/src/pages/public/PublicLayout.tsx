import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { useSession } from "../../session";

export function BrandMark({ className = "brand-mark" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <path d="M5 23 L16 8 L27 23" />
      <circle cx="16" cy="20.5" r="2.8" />
    </svg>
  );
}

export default function PublicLayout() {
  const { session, home } = useSession();
  const { pathname, hash } = useLocation();
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const on = () => setScrolled(window.scrollY > 8);
    on();
    window.addEventListener("scroll", on, { passive: true });
    return () => window.removeEventListener("scroll", on);
  }, []);
  useEffect(() => {
    setOpen(false);
    if (hash) document.querySelector(hash)?.scrollIntoView({ behavior: "smooth" });
    else window.scrollTo({ top: 0 });
  }, [pathname, hash]);

  return (
    <div className="site">
      <header className={`site-header${scrolled ? " scrolled" : ""}`}>
        <Link to="/" className="site-brand" aria-label="Parallax home">
          <BrandMark />
          <span>Parallax</span>
        </Link>
        <button type="button" className="site-menu-toggle" aria-expanded={open} aria-controls="site-nav" onClick={() => setOpen((v) => !v)}>
          Menu
        </button>
        <nav id="site-nav" className={`site-nav${open ? " open" : ""}`} aria-label="Site">
          <Link to="/#modules">Modules</Link>
          <Link to="/#how">How it works</Link>
          <Link to="/#privacy">Privacy</Link>
          <Link to="/#roles">Who uses it</Link>
          {session ? (
            <Link to={home()} className="btn btn-primary">
              Open the console
            </Link>
          ) : (
            <>
              <NavLink to="/signin" className="site-nav-quiet">
                Sign in
              </NavLink>
              <Link to="/signup" className="btn btn-primary">
                Request access
              </Link>
            </>
          )}
        </nav>
      </header>
      <main className="site-main">
        <Outlet />
      </main>
      <footer className="site-footer">
        <div className="site-footer-inner">
          <div className="site-brand">
            <BrandMark />
            <span>Parallax</span>
          </div>
          <p className="muted">
            An automated agentic platform for campus surveillance. Final Year Project, BS Data Science, NUST SEECS, MachVis lab, 2026 to 2027.
          </p>
          <p className="muted">Runs inside the lab network. No face recognition, no names, every decision on the record.</p>
        </div>
      </footer>
    </div>
  );
}
