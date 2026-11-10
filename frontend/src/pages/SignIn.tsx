import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { useSession } from "../session";

export default function SignInPage() {
  const { signIn, session } = useSession();
  const navigate = useNavigate();
  const [pseudonym, setPseudonym] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await signIn(pseudonym.trim(), password);
      navigate("/review");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sign in failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page narrow">
      <h1>Sign in</h1>
      <p className="muted">
        Use the pseudonym and password an administrator gave you. Accounts are local to the lab network, and every sign in is logged.
      </p>
      {session ? (
        <p>
          Signed in as <span className="mono">{session.pseudonym}</span>.
        </p>
      ) : (
        <form className="form-stack" onSubmit={submit}>
          <label>
            <span>Pseudonym</span>
            <input value={pseudonym} onChange={(e) => setPseudonym(e.target.value)} autoComplete="username" autoFocus required />
          </label>
          <label>
            <span>Password</span>
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
          </label>
          {error ? (
            <p className="form-error" role="alert">
              {error} Check the pseudonym and password, or ask an administrator to reset the account.
            </p>
          ) : null}
          <button type="submit" className="btn btn-primary" disabled={busy}>
            {busy ? "Signing in" : "Sign in"}
          </button>
        </form>
      )}
    </div>
  );
}
