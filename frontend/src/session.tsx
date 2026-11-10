import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { auth, sessionToken, setSessionToken, type Session } from "./api";

interface SessionState {
  session: Session | null;
  checking: boolean;
  signIn: (pseudonym: string, password: string) => Promise<void>;
  signOut: () => Promise<void>;
  hasRole: (...roles: string[]) => boolean;
}

const Ctx = createContext<SessionState | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  const [checking, setChecking] = useState<boolean>(!!sessionToken());

  useEffect(() => {
    if (!sessionToken()) return;
    auth
      .me()
      .then(setSession)
      .catch(() => setSessionToken(null))
      .finally(() => setChecking(false));
  }, []);

  const signIn = useCallback(async (pseudonym: string, password: string) => {
    const s = await auth.login(pseudonym, password);
    setSessionToken(s.token);
    setSession({ pseudonym: s.pseudonym, roles: s.roles });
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
    (...roles: string[]) => !!session && (session.roles.includes("admin") || roles.some((r) => session.roles.includes(r))),
    [session],
  );

  return <Ctx.Provider value={{ session, checking, signIn, signOut, hasRole }}>{children}</Ctx.Provider>;
}

export function useSession(): SessionState {
  const c = useContext(Ctx);
  if (!c) throw new Error("useSession must be used inside SessionProvider.");
  return c;
}
