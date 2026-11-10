import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { auth } from "../../api";
import { homeFor, useSession } from "../../session";
import { trackPointer } from "./widgets";

// A decorative panel beside every account form: two camera tiles that follow one person across
// cameras, drifting with the pointer. It carries no information, so screen readers skip it.
function AuthArt() {
  return (
    <aside className="auth-art" aria-hidden="true">
      <span className="auth-art-ring" />
      <div className="auth-art-stage">
        <div className="auth-art-tile one">
          <span className="auth-art-scan" />
          <span className="auth-art-box a">
            <span>P17</span>
          </span>
          <span className="auth-art-name">Gate</span>
        </div>
        <div className="auth-art-tile two">
          <span className="auth-art-scan" />
          <span className="auth-art-box b">
            <span>P17</span>
          </span>
          <span className="auth-art-name">Library</span>
        </div>
        <svg className="auth-art-link" viewBox="0 0 560 320" fill="none">
          <path d="M80 150 C 200 60, 300 300, 420 200" />
        </svg>
      </div>
      <p className="auth-art-title">
        The same person,
        <br />
        across cameras and <em>days</em>.
      </p>
      <p className="auth-art-note">Accounts are approved by an administrator. No face recognition, no names.</p>
    </aside>
  );
}

function AuthCard({ title, lead, children, foot }: { title: string; lead?: string; children: ReactNode; foot?: ReactNode }) {
  return (
    <div className="auth-wrap" onMouseMove={trackPointer}>
      <AuthArt />
      <div className="auth-main">
        <div className="auth-card fade-in">
          <h1>{title}</h1>
          {lead ? <p className="muted">{lead}</p> : null}
          {children}
        </div>
        {foot ? <div className="auth-foot fade-in delay-1">{foot}</div> : null}
      </div>
    </div>
  );
}

function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="field-block">
      <span>{label}</span>
      {children}
      {hint ? <small className="muted">{hint}</small> : null}
    </label>
  );
}

declare global {
  interface Window {
    google?: {
      accounts: {
        id: {
          initialize: (o: { client_id: string; callback: (r: { credential: string }) => void }) => void;
          renderButton: (el: HTMLElement, o: Record<string, unknown>) => void;
        };
      };
    };
  }
}

// The Google button. Google's script is loaded only on this page and only when the site has a
// Google client id; only identity is exchanged, never footage.
function GoogleButton({ clientId, onCredential }: { clientId: string; onCredential: (c: string) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let cancelled = false;
    const render = () => {
      if (cancelled || !window.google || !box.current) return;
      window.google.accounts.id.initialize({ client_id: clientId, callback: (r) => onCredential(r.credential) });
      window.google.accounts.id.renderButton(box.current, { theme: "outline", size: "large", text: "signin_with", width: 320 });
    };
    if (window.google) render();
    else {
      const s = document.createElement("script");
      s.src = "https://accounts.google.com/gsi/client";
      s.async = true;
      s.onload = render;
      s.onerror = () => setFailed(true);
      document.head.appendChild(s);
    }
    return () => {
      cancelled = true;
    };
  }, [clientId, onCredential]);
  return failed ? <p className="muted">Google sign in could not load. Check the network, or sign in with your password.</p> : <div ref={box} className="google-box" />;
}

export function SignInPage() {
  const { signIn, signInWithGoogle, config, session } = useSession();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const [identifier, setIdentifier] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const next = params.get("next");

  const go = (roles: string[]) => navigate(next || homeFor({ pseudonym: "", roles }), { replace: true });

  useEffect(() => {
    if (session) go(session.roles);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      go((await signIn(identifier.trim(), password)).roles);
    } catch (err) {
      setError(err instanceof Error ? err.message.replace(/^\d+\s*/, "") : "Sign in failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthCard
      title="Sign in"
      lead="Use your pseudonym or email. Every sign in is recorded."
      foot={
        config?.allow_signup !== false ? (
          <p>
            No account yet? <Link to="/signup">Request access</Link>
          </p>
        ) : null
      }
    >
      {config?.google_client_id ? (
        <>
          <GoogleButton
            clientId={config.google_client_id}
            onCredential={(c) => {
              setError(null);
              signInWithGoogle(c)
                .then((s) => go(s.roles))
                .catch((err) => setError(err instanceof Error ? err.message.replace(/^\d+\s*/, "") : "Google sign in failed."));
            }}
          />
          <div className="divider">
            <span>or</span>
          </div>
        </>
      ) : null}
      <form className="form-stack" onSubmit={submit}>
        <Field label="Pseudonym or email">
          <input value={identifier} onChange={(e) => setIdentifier(e.target.value)} autoComplete="username" autoFocus required />
        </Field>
        <Field label="Password">
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
        </Field>
        <div className="form-row">
          <Link to="/forgot-password">Forgot password?</Link>
        </div>
        {error ? (
          <p className="form-error" role="alert">
            {error}
          </p>
        ) : null}
        <button type="submit" className="btn btn-primary btn-block" disabled={busy}>
          {busy ? "Signing in" : "Sign in"}
        </button>
      </form>
    </AuthCard>
  );
}

export function SignUpPage() {
  const { config } = useSession();
  const [form, setForm] = useState({ pseudonym: "", email: "", password: "", confirm: "", requested_role: "operator" });
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const set = (k: keyof typeof form) => (e: { target: { value: string } }) => setForm({ ...form, [k]: e.target.value });

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (form.password !== form.confirm) {
      setError("The two passwords do not match.");
      return;
    }
    setBusy(true);
    try {
      const r = await auth.signup({ pseudonym: form.pseudonym.trim().toLowerCase(), email: form.email.trim(), password: form.password, requested_role: form.requested_role });
      setDone(r.message);
    } catch (err) {
      setError(err instanceof Error ? err.message.replace(/^\d+\s*/, "") : "The request failed.");
    } finally {
      setBusy(false);
    }
  }

  if (config && !config.allow_signup) {
    return (
      <AuthCard title="Request access" foot={<Link to="/signin">Back to sign in</Link>}>
        <p>Sign up is closed on this site. Ask an administrator for an account.</p>
      </AuthCard>
    );
  }
  return (
    <AuthCard
      title="Request access"
      lead="An administrator approves every account and chooses its role. Use a pseudonym, never your real name."
      foot={
        <p>
          Already have an account? <Link to="/signin">Sign in</Link>
        </p>
      }
    >
      {done ? (
        <div className="notice notice-ok fade-in" role="status">
          <strong>Request sent.</strong> {done}
        </div>
      ) : (
        <form className="form-stack" onSubmit={submit}>
          <Field label="Pseudonym" hint="3 to 32 lowercase letters or digits, for example ann03.">
            <input value={form.pseudonym} onChange={set("pseudonym")} autoComplete="username" required />
          </Field>
          <Field
            label="Email"
            hint={config?.allowed_email_domains.length ? `Use an address at ${config.allowed_email_domains.join(" or ")}.` : "Used only for sign in and password resets."}
          >
            <input type="email" value={form.email} onChange={set("email")} autoComplete="email" required />
          </Field>
          <Field label="Role you need">
            <select value={form.requested_role} onChange={set("requested_role")}>
              <option value="operator">Operator: live wall, cases and search</option>
              <option value="annotator">Annotator: review labels</option>
              <option value="adjudicator">Adjudicator: settle label disagreements</option>
            </select>
          </Field>
          <Field label="Password" hint="At least 10 characters.">
            <input type="password" value={form.password} onChange={set("password")} autoComplete="new-password" minLength={10} required />
          </Field>
          <Field label="Confirm password">
            <input type="password" value={form.confirm} onChange={set("confirm")} autoComplete="new-password" required />
          </Field>
          {error ? (
            <p className="form-error" role="alert">
              {error}
            </p>
          ) : null}
          <button type="submit" className="btn btn-primary btn-block" disabled={busy}>
            {busy ? "Sending" : "Request access"}
          </button>
        </form>
      )}
    </AuthCard>
  );
}

export function ForgotPasswordPage() {
  const [identifier, setIdentifier] = useState("");
  const [done, setDone] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    try {
      setDone((await auth.forgot(identifier.trim())).message);
    } catch {
      setDone("The request could not be sent. Check that the server is running, then try again.");
    } finally {
      setBusy(false);
    }
  }
  return (
    <AuthCard title="Forgot password" lead="Enter your pseudonym or email. You will get a link that works once, for one hour." foot={<Link to="/signin">Back to sign in</Link>}>
      {done ? (
        <div className="notice notice-ok fade-in" role="status">
          {done}
        </div>
      ) : (
        <form className="form-stack" onSubmit={submit}>
          <Field label="Pseudonym or email">
            <input value={identifier} onChange={(e) => setIdentifier(e.target.value)} autoFocus required />
          </Field>
          <button type="submit" className="btn btn-primary btn-block" disabled={busy}>
            {busy ? "Sending" : "Send reset link"}
          </button>
        </form>
      )}
    </AuthCard>
  );
}

export function ResetPasswordPage() {
  const [params] = useSearchParams();
  const token = params.get("token") ?? "";
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);
  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (password !== confirm) {
      setError("The two passwords do not match.");
      return;
    }
    try {
      setDone((await auth.reset(token, password)).message);
    } catch (err) {
      setError(err instanceof Error ? err.message.replace(/^\d+\s*/, "") : "The reset failed.");
    }
  }
  if (!token) {
    return (
      <AuthCard title="Reset password" foot={<Link to="/forgot-password">Ask for a new link</Link>}>
        <p>This page needs the link from your reset message. Ask for a new one if it is lost.</p>
      </AuthCard>
    );
  }
  return (
    <AuthCard title="Choose a new password" foot={<Link to="/signin">Back to sign in</Link>}>
      {done ? (
        <div className="notice notice-ok fade-in" role="status">
          {done} <Link to="/signin">Sign in</Link>
        </div>
      ) : (
        <form className="form-stack" onSubmit={submit}>
          <Field label="New password" hint="At least 10 characters.">
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="new-password" minLength={10} required autoFocus />
          </Field>
          <Field label="Confirm new password">
            <input type="password" value={confirm} onChange={(e) => setConfirm(e.target.value)} autoComplete="new-password" required />
          </Field>
          {error ? (
            <p className="form-error" role="alert">
              {error}
            </p>
          ) : null}
          <button type="submit" className="btn btn-primary btn-block">
            Change password
          </button>
        </form>
      )}
    </AuthCard>
  );
}
