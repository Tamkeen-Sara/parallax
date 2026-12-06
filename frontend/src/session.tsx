import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { auth, setSessionToken, type AuthConfig, type Session } from "./api";

// Sign in state. The server sets an HttpOnly session cookie, so the session survives a reload
// and images, camera streams and the live feed work without the page touching the token.

// Roles are held per site; the session lists the ones on the site this tab works on, as the server
// computed them. site_admin already includes viewer, operator, annotator and adjudicator there.
export type Role = "viewer" | "operator" | "annotator" | "adjudicator" | "site_admin" | "admin";

interface SessionState {
  session: Session | null;
  checking: boolean;
  config: AuthConfig | null;
  signIn: (identifier: string, password: string) => Promise<Session>;
  signInWithGoogle: (credential: string) => Promise<Session>;
  signOut: () => Promise<void>;
  /** Whether the account may open screens for one of these roles on this site. An admin may open all,
   *  a site admin all but account management, and a viewer reads what an operator reads. */
  hasRole: (...roles: Role[]) => boolean;
  /** Whether the account may change things an operator changes (acknowledge, correct, ask). */
  canAct: boolean;
  /** True only when the account itself holds one of the roles. Admins do not count as everything. */
  isRole: (...roles: Role[]) => boolean;
  home: () => string;
}

const Ctx = createContext<SessionState | null>(null);

export function homeFor(session: Session | null): string {
  if (!session) return "/";
  const r = session.roles;
  if (r.includes("admin") || r.includes("site_admin")) return "/admin/overview";
  if (r.includes("operator") || r.includes("viewer")) return "/live";
  if (r.includes("annotator")) return "/work";
  if (r.includes("adjudicator")) return "/adjudicate";
  return "/";
}

export function SessionProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  const [checking, setChecking] = useState(true);
  const [config, setConfig] = useState<AuthConfig | null>(null);

  useEffect(() => {
    auth.config().then(setConfig).catch(() => setConfig(null));
    auth
      .me()
      .then(setSession)
      .catch(() => setSession(null))
      .finally(() => setChecking(false));
  }, []);

  const signIn = useCallback(async (identifier: string, password: string) => {
    const s = await auth.login(identifier, password);
    setSessionToken(s.token);
    const next = { pseudonym: s.pseudonym, roles: s.roles, site_roles: s.site_roles };
    setSession(next);
    return next;
  }, []);

  const signInWithGoogle = useCallback(async (credential: string) => {
    const s = await auth.google(credential);
    setSessionToken(s.token);
    const next = { pseudonym: s.pseudonym, roles: s.roles, site_roles: s.site_roles };
    setSession(next);
    return next;
  }, []);

  const signOut = useCallback(async () => {
    try {
      await auth.logout();
    } finally {
      setSessionToken(null);
      setSession(null);
    }
  }, []);

  const hasRole = useCallback(
    (...roles: Role[]) => {
      if (!session) return false;
      const held = session.roles;
      if (held.includes("admin") || roles.some((r) => held.includes(r))) return true;
      if (held.includes("site_admin")) return true;
      return held.includes("viewer") && roles.includes("operator");
    },
    [session],
  );
  const canAct = !!session && ["operator", "site_admin", "admin"].some((r) => session.roles.includes(r));

  const isRole = useCallback((...roles: Role[]) => !!session && roles.some((r) => session.roles.includes(r)), [session]);

  return (
    <Ctx.Provider value={{ session, checking, config, signIn, signInWithGoogle, signOut, hasRole, canAct, isRole, home: () => homeFor(session) }}>
      {children}
    </Ctx.Provider>
  );
}

export function useSession(): SessionState {
  const c = useContext(Ctx);
  if (!c) throw new Error("useSession must be used inside SessionProvider.");
  return c;
}
