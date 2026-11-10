import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { auth, setSessionToken, type AuthConfig, type Session } from "./api";

// Sign in state. The server sets an HttpOnly session cookie, so the session survives a reload
// and images, camera streams and the live feed work without the page touching the token.

export type Role = "operator" | "annotator" | "adjudicator" | "admin";

interface SessionState {
  session: Session | null;
  checking: boolean;
  config: AuthConfig | null;
  signIn: (identifier: string, password: string) => Promise<Session>;
  signInWithGoogle: (credential: string) => Promise<Session>;
  signOut: () => Promise<void>;
  hasRole: (...roles: Role[]) => boolean;
  /** True only when the account itself holds one of the roles. Admins do not count as everything. */
  isRole: (...roles: Role[]) => boolean;
  home: () => string;
}

const Ctx = createContext<SessionState | null>(null);

export function homeFor(session: Session | null): string {
  if (!session) return "/";
  const r = session.roles;
  if (r.includes("admin")) return "/admin/overview";
  if (r.includes("operator")) return "/live";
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
    const next = { pseudonym: s.pseudonym, roles: s.roles };
    setSession(next);
    return next;
  }, []);

  const signInWithGoogle = useCallback(async (credential: string) => {
    const s = await auth.google(credential);
    setSessionToken(s.token);
    const next = { pseudonym: s.pseudonym, roles: s.roles };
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
    (...roles: Role[]) => !!session && (session.roles.includes("admin") || roles.some((r) => session.roles.includes(r))),
    [session],
  );

  const isRole = useCallback((...roles: Role[]) => !!session && roles.some((r) => session.roles.includes(r)), [session]);

  return (
    <Ctx.Provider value={{ session, checking, config, signIn, signInWithGoogle, signOut, hasRole, isRole, home: () => homeFor(session) }}>
      {children}
    </Ctx.Provider>
  );
}

export function useSession(): SessionState {
  const c = useContext(Ctx);
  if (!c) throw new Error("useSession must be used inside SessionProvider.");
  return c;
}
