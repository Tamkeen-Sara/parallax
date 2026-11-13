"""Accounts, sign in and roles, for the lab network.

Accounts live in the store (kind ``user``). Passwords are never stored: only a salted PBKDF2-SHA256
hash from Python's standard library (``hashlib.pbkdf2_hmac``, 200,000 iterations), compared in
constant time. Signing in returns a random session token (``secrets.token_urlsafe``) that expires
after ``auth.session_hours``; the store keeps only its SHA-256 hash. The token is sent back as a
bearer token and as an HttpOnly, SameSite=Strict cookie, so images, camera streams and the
WebSocket work without the page handling it.

Roles: ``operator`` (the live desk), ``annotator`` (reviews assigned items), ``adjudicator``
(settles disagreements) and ``admin`` (everything, including users). People are known by a
pseudonym in every study table; an email address, when given, is kept only for sign in and
password resets.

Sign up creates a pending account with no role. An administrator approves it and chooses its
roles. A forgotten password gets a one-time reset link that expires after an hour: it is emailed
when an SMTP server is configured, and otherwise an administrator hands it over. The reply to a
reset request never says whether the account exists. After ten failed sign ins in fifteen
minutes an account is locked for fifteen minutes.

Google sign in is optional and off unless ``auth.google_client_id`` is set. The Google ID token is
verified with Google's ``google-auth`` library, the email must be verified and, when
``auth.allowed_email_domains`` is set, belong to one of those domains. A new Google account is
pending until an administrator approves it, like any other. Only identity is exchanged with
Google; no footage or derived data is involved.

Every sign in, failure, sign up, approval, role change, reset and sign out is logged.
"""

from __future__ import annotations

from fastapi import Request  # noqa: E402 (kept at module level so annotations resolve)
import hashlib
import hmac
import os
import re
import secrets
import smtplib
import time
from email.message import EmailMessage
from typing import Any, Callable, Optional

ROLES = ("operator", "annotator", "adjudicator", "admin")
ITERATIONS = 200_000
RESET_SECONDS = 3600
LOCK_FAILURES = 10
LOCK_WINDOW = 15 * 60
COOKIE = "parallax_session"


def cookie_name(ctx: Any) -> str:
    """The session cookie name of one site. Browsers share cookies between localhost ports, so two servers
    on one machine would otherwise overwrite each other's sign in; the site name keeps them apart."""
    site = "".join(ch if ch.isalnum() else "_" for ch in str(getattr(ctx.settings, "site", "") or ""))
    return f"{COOKIE}_{site}" if site else COOKIE
PSEUDONYM_RE = re.compile(r"^[a-z][a-z0-9_.-]{2,31}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(RuntimeError):
    pass


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS).hex()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cfg(ctx: Any) -> Any:
    return getattr(ctx.settings, "auth", None)


def _check_password(password: str) -> None:
    if len(password) < 10:
        raise AuthError("A password needs at least 10 characters.")


def _check_pseudonym(pseudonym: str) -> str:
    p = pseudonym.strip().lower()
    if not PSEUDONYM_RE.match(p):
        raise AuthError("A pseudonym is 3 to 32 lowercase letters, digits, dots, dashes or underscores, starting with a "
                        "letter, such as ann03. Never use a real name.")
    return p


def _find_by_email(ctx: Any, email: str) -> Optional[dict[str, Any]]:
    email = email.strip().lower()
    for u in ctx.store.query("user", limit=100_000):
        if u.get("email") == email:
            return u
    return None


def _status(u: dict[str, Any]) -> str:
    """Accounts made before statuses existed carry ``active: True`` instead; they count as active."""
    return u.get("status") or ("active" if u.get("active", True) else "disabled")


def _put_user(ctx: Any, user: dict[str, Any]) -> None:
    user["status"] = _status(user)
    ctx.store.put("user", user["pseudonym"], user, ts=user.get("created_at", time.time()), status=user["status"])


def public_user(u: dict[str, Any]) -> dict[str, Any]:
    return {"pseudonym": u["pseudonym"], "roles": u["roles"], "status": _status(u), "email": u.get("email"),
            "google": bool(u.get("google_sub")), "created_at": u.get("created_at"), "requested_role": u.get("requested_role")}


def create_user(ctx: Any, pseudonym: str, password: str, roles: list[str], email: Optional[str] = None,
                by: str = "cli") -> dict[str, Any]:
    """An active account with roles, made by an administrator or from the command line."""
    p = _check_pseudonym(pseudonym)
    bad = [r for r in roles if r not in ROLES]
    if bad or not roles:
        raise AuthError(f"Roles must be chosen from {', '.join(ROLES)}.")
    _check_password(password)
    if ctx.store.get("user", p):
        raise AuthError(f"The pseudonym {p} is taken.")
    salt = secrets.token_bytes(16)
    user = {"pseudonym": p, "roles": sorted(set(roles)), "status": "active", "salt": salt.hex(),
            "hash": _hash(password, salt), "email": (email or "").strip().lower() or None, "created_at": time.time(),
            "approved_by": by}
    _put_user(ctx, user)
    ctx.log.append("auth.user_created", "auth", {"pseudonym": p, "roles": user["roles"], "by": by})
    return public_user(user)


def sign_up(ctx: Any, pseudonym: str, email: str, password: str, requested_role: str) -> dict[str, Any]:
    """A pending account with no role, until an administrator approves it."""
    cfg = _cfg(ctx)
    if cfg is not None and not cfg.allow_signup:
        raise AuthError("Sign up is closed on this site. Ask an administrator for an account.")
    p = _check_pseudonym(pseudonym)
    email = email.strip().lower()
    if not EMAIL_RE.match(email):
        raise AuthError("Enter a valid email address; it is used only for sign in and password resets.")
    _domain_ok(ctx, email)
    if requested_role not in ROLES or requested_role == "admin":
        raise AuthError("Request the operator, annotator or adjudicator role. Administrators are appointed.")
    _check_password(password)
    if ctx.store.get("user", p) or _find_by_email(ctx, email):
        raise AuthError("That pseudonym or email is already registered. Sign in, or use Forgot password.")
    salt = secrets.token_bytes(16)
    user = {"pseudonym": p, "roles": [], "status": "pending", "salt": salt.hex(), "hash": _hash(password, salt),
            "email": email, "requested_role": requested_role, "created_at": time.time()}
    _put_user(ctx, user)
    ctx.log.append("auth.sign_up", "auth", {"pseudonym": p, "requested_role": requested_role})
    return public_user(user)


def approve(ctx: Any, admin: str, pseudonym: str, roles: list[str]) -> dict[str, Any]:
    u = ctx.store.get("user", pseudonym)
    if u is None:
        raise AuthError(f"No account {pseudonym}.")
    bad = [r for r in roles if r not in ROLES]
    if bad or not roles:
        raise AuthError(f"Roles must be chosen from {', '.join(ROLES)}.")
    u.update({"roles": sorted(set(roles)), "status": "active", "approved_by": admin})
    _put_user(ctx, u)
    ctx.log.append("auth.approved", "auth", {"pseudonym": pseudonym, "roles": u["roles"], "by": admin})
    return public_user(u)


def set_status(ctx: Any, admin: str, pseudonym: str, status: str) -> dict[str, Any]:
    if status not in ("active", "disabled"):
        raise AuthError("Status must be active or disabled.")
    u = ctx.store.get("user", pseudonym)
    if u is None:
        raise AuthError(f"No account {pseudonym}.")
    if pseudonym == admin and status == "disabled":
        raise AuthError("You cannot disable your own account.")
    u["status"] = status
    _put_user(ctx, u)
    ctx.log.append("auth.status", "auth", {"pseudonym": pseudonym, "status": status, "by": admin})
    return public_user(u)


def _locked(ctx: Any, pseudonym: str) -> bool:
    recent = [r for r in ctx.store.query("auth_failure", status=pseudonym, ts_from=time.time() - LOCK_WINDOW, limit=100)]
    return len(recent) >= LOCK_FAILURES


def _session(ctx: Any, user: dict[str, Any], how: str) -> dict[str, Any]:
    cfg = _cfg(ctx)
    hours = cfg.session_hours if cfg is not None else 12
    token = secrets.token_urlsafe(32)
    session = {"pseudonym": user["pseudonym"], "roles": user["roles"], "expires": time.time() + hours * 3600}
    ctx.store.put("session", _sha(token), session, ts=time.time())
    ctx.log.append("auth.sign_in", "auth", {"pseudonym": user["pseudonym"], "roles": user["roles"], "how": how})
    return {"token": token, "pseudonym": user["pseudonym"], "roles": user["roles"], "expires": session["expires"]}


def sign_in(ctx: Any, identifier: str, password: str) -> dict[str, Any]:
    """Sign in with a pseudonym or email and a password."""
    ident = identifier.strip().lower()
    user = _find_by_email(ctx, ident) if "@" in ident else ctx.store.get("user", ident)
    key = user["pseudonym"] if user else ident
    if _locked(ctx, key):
        raise AuthError("Too many failed attempts. Wait fifteen minutes, or use Forgot password.")
    ok = bool(user and user.get("hash")) and hmac.compare_digest(_hash(password, bytes.fromhex(user["salt"])), user["hash"])
    if not ok:
        ctx.store.put("auth_failure", f"{key}-{time.time_ns()}", {"pseudonym": key}, ts=time.time(), status=key)
        ctx.log.append("auth.sign_in_failed", "auth", {"pseudonym": key})
        raise AuthError("Unknown pseudonym or email, or wrong password.")
    if _status(user) == "pending":
        raise AuthError("Your account is waiting for an administrator to approve it.")
    if _status(user) != "active":
        raise AuthError("This account is disabled. Ask an administrator.")
    return _session(ctx, user, "password")


def session_for(ctx: Any, token: Optional[str]) -> Optional[dict[str, Any]]:
    if not token:
        return None
    s = ctx.store.get("session", _sha(token))
    if not s or s["expires"] < time.time():
        return None
    u = ctx.store.get("user", s["pseudonym"])
    if not u or _status(u) != "active":
        return None
    return {**s, "roles": u["roles"]}


def sign_out(ctx: Any, token: str) -> None:
    key = _sha(token)
    s = ctx.store.get("session", key)
    if s:
        ctx.store.put("session", key, {**s, "expires": 0}, ts=time.time())
        ctx.log.append("auth.sign_out", "auth", {"pseudonym": s["pseudonym"]})


def _smtp_ready() -> bool:
    return bool(os.environ.get("PARALLAX_SMTP_HOST") and os.environ.get("PARALLAX_SMTP_FROM"))


def _send_reset_email(to: str, link: str) -> None:
    msg = EmailMessage()
    msg["Subject"] = "Parallax password reset"
    msg["From"] = os.environ["PARALLAX_SMTP_FROM"]
    msg["To"] = to
    msg.set_content(f"Someone asked to reset your Parallax password. If it was you, open this link within an hour:\n\n{link}\n\n"
                    "If it was not you, ignore this message; your password has not changed.")
    with smtplib.SMTP(os.environ["PARALLAX_SMTP_HOST"], int(os.environ.get("PARALLAX_SMTP_PORT", "587")), timeout=15) as s:
        s.starttls()
        if os.environ.get("PARALLAX_SMTP_USER"):
            s.login(os.environ["PARALLAX_SMTP_USER"], os.environ.get("PARALLAX_SMTP_PASSWORD", ""))
        s.send_message(msg)


def _reset_link(ctx: Any, token: str) -> str:
    cfg = _cfg(ctx)
    base = (cfg.public_url if cfg is not None else "") or "http://localhost:8000"
    return f"{base.rstrip('/')}/reset-password?token={token}"


def issue_reset(ctx: Any, pseudonym: str, by: str) -> str:
    """Create a one-time reset link for an account and return it."""
    u = ctx.store.get("user", pseudonym)
    if u is None:
        raise AuthError(f"No account {pseudonym}.")
    token = secrets.token_urlsafe(32)
    ctx.store.put("password_reset", _sha(token), {"pseudonym": pseudonym, "expires": time.time() + RESET_SECONDS,
                                                  "used": False, "by": by}, ts=time.time(), status="issued")
    ctx.log.append("auth.reset_issued", "auth", {"pseudonym": pseudonym, "by": by})
    return _reset_link(ctx, token)


def request_reset(ctx: Any, identifier: str) -> dict[str, str]:
    """Handle Forgot password. The reply is the same whether or not the account exists."""
    ident = identifier.strip().lower()
    user = _find_by_email(ctx, ident) if "@" in ident else ctx.store.get("user", ident)
    delivery = "email" if _smtp_ready() else "admin"
    if user:
        if delivery == "email" and user.get("email"):
            _send_reset_email(user["email"], issue_reset(ctx, user["pseudonym"], "self"))
        else:
            ctx.store.put("reset_request", user["pseudonym"], {"pseudonym": user["pseudonym"], "requested_at": time.time()},
                          ts=time.time(), status="open")
            ctx.log.append("auth.reset_requested", "auth", {"pseudonym": user["pseudonym"]})
    if delivery == "email":
        return {"message": "If that account exists, a reset link is on its way to its email address. It works for one hour."}
    return {"message": "If that account exists, an administrator has been asked to send you a reset link."}


def reset_password(ctx: Any, token: str, new_password: str) -> None:
    rec = ctx.store.get("password_reset", _sha(token))
    if not rec or rec["used"] or rec["expires"] < time.time():
        raise AuthError("This reset link is invalid or has expired. Ask for a new one.")
    _check_password(new_password)
    u = ctx.store.get("user", rec["pseudonym"])
    salt = secrets.token_bytes(16)
    u.update({"salt": salt.hex(), "hash": _hash(new_password, salt)})
    _put_user(ctx, u)
    rec["used"] = True
    ctx.store.put("password_reset", _sha(token), rec, ts=time.time(), status="used")
    ctx.store.put("reset_request", u["pseudonym"], {"pseudonym": u["pseudonym"], "closed_at": time.time()}, ts=time.time(),
                  status="closed")
    ctx.log.append("auth.password_reset", "auth", {"pseudonym": u["pseudonym"]})


def _domain_ok(ctx: Any, email: str) -> None:
    cfg = _cfg(ctx)
    domains = [d.lower().lstrip("@") for d in (cfg.allowed_email_domains if cfg is not None else [])]
    if domains and email.split("@")[-1] not in domains:
        raise AuthError(f"Only email addresses at {', '.join(domains)} may use this site.")


def google_sign_in(ctx: Any, credential: str, verifier: Optional[Callable[[str, str], dict[str, Any]]] = None) -> dict[str, Any]:
    """Sign in with a Google ID token. A new Google account is created pending approval."""
    cfg = _cfg(ctx)
    if cfg is None or not cfg.google_client_id:
        raise AuthError("Google sign in is not enabled on this site.")
    if verifier is None:
        try:
            from google.auth.transport import requests as g_requests
            from google.oauth2 import id_token
        except ImportError as e:
            raise AuthError("Google sign in needs the google-auth package: pip install -e '.[auth]'") from e
        verifier = lambda tok, aud: id_token.verify_oauth2_token(tok, g_requests.Request(), aud)  # noqa: E731
    try:
        info = verifier(credential, cfg.google_client_id)
    except ValueError as e:
        raise AuthError("Google could not confirm this sign in. Try again.") from e
    if not info.get("email_verified"):
        raise AuthError("Your Google email address is not verified.")
    email = str(info["email"]).lower()
    _domain_ok(ctx, email)
    sub = str(info["sub"])
    user = next((u for u in ctx.store.query("user", limit=100_000) if u.get("google_sub") == sub), None) or _find_by_email(ctx, email)
    if user is None:
        base = re.sub(r"[^a-z0-9_.-]", "", email.split("@")[0].lower())[:20] or "user"
        pseudonym = f"g.{base}"
        while ctx.store.get("user", pseudonym):
            pseudonym = f"g.{base}{secrets.randbelow(1000)}"
        user = {"pseudonym": pseudonym, "roles": [], "status": "pending", "email": email, "google_sub": sub,
                "requested_role": "operator", "created_at": time.time()}
        _put_user(ctx, user)
        ctx.log.append("auth.sign_up", "auth", {"pseudonym": pseudonym, "requested_role": "operator", "how": "google"})
        raise AuthError("Your Google account is registered and waiting for an administrator to approve it.")
    if not user.get("google_sub"):
        user["google_sub"] = sub
        _put_user(ctx, user)
    if _status(user) == "pending":
        raise AuthError("Your account is waiting for an administrator to approve it.")
    if _status(user) != "active":
        raise AuthError("This account is disabled. Ask an administrator.")
    return _session(ctx, user, "google")


def token_from(authorization: Optional[str], cookie: Optional[str]) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1]
    return cookie or None


def requirer(ctx: Any) -> Callable[..., Any]:
    """A FastAPI dependency factory: ``Depends(require("admin", "adjudicator"))``."""
    from fastapi import Header, HTTPException

    def require(*roles: str) -> Callable[..., dict[str, Any]]:
        def dep(request: Request, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
            s = session_for(ctx, token_from(authorization, request.cookies.get(cookie_name(ctx))))
            if s is None:
                raise HTTPException(status_code=401, detail="Sign in first. Your session may have expired.")
            if roles and not ({"admin", *roles} & set(s["roles"])):
                raise HTTPException(status_code=403, detail=f"This needs one of the roles {sorted(roles)}.")
            return s
        return dep

    return require


# Which roles may use which part of the API when auth.required is on. Paths are matched by prefix,
# first match wins. Annotation endpoints check roles themselves.
OPEN_PATHS = ("/api/health", "/api/auth/")
ROUTE_ROLES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("/api/annotate/", "*", ("annotator", "adjudicator")),
    ("/api/users", "*", ()),
    ("/api/registry", "*", ()),
    ("/api/eval", "*", ()),
    ("/api/training", "*", ()),
    ("/api/analysis", "*", ()),
    ("/api/pipeline", "*", ()),
    ("/api/log/verify", "*", ("operator",)),
    ("/api/search/image", "POST", ("operator",)),
    ("/api/", "*", ("operator",)),
    ("/ws", "*", ("operator",)),
    ("/metrics", "*", ("operator",)),
)


def allowed_roles(path: str, method: str) -> Optional[tuple[str, ...]]:
    """Roles (besides admin) allowed on a path, or None when the path needs no sign in."""
    if any(path == p or path.startswith(p) for p in OPEN_PATHS) or not (path.startswith("/api") or path in ("/ws", "/metrics")):
        return None
    for prefix, m, roles in ROUTE_ROLES:
        if path.startswith(prefix) and (m == "*" or m == method):
            return roles
    return ("operator",)
