"""Accounts, sign in and roles, for the lab network.

Accounts live in the store (kind ``user``). Passwords are never stored: only a salted PBKDF2-SHA256
hash from Python's standard library (``hashlib.pbkdf2_hmac``, 200,000 iterations), compared in
constant time. Signing in returns a random session token (``secrets.token_urlsafe``) that expires
after ``auth.session_hours``; the store keeps only its SHA-256 hash. The token is sent back as a
bearer token and as an HttpOnly, SameSite=Strict cookie, so images, camera streams and the
WebSocket work without the page handling it.

Roles: ``viewer`` (sees a site's desk, cases and results but changes nothing and cannot search by
photo), ``operator`` (the live desk), ``annotator`` (reviews assigned items), ``adjudicator``
(settles disagreements), ``site_admin`` (everything on one site except accounts) and ``admin``
(everything on every site, including accounts). Roles are held per site, as a map from site id to
roles, where ``*`` means every site: ``{"meva_a": ["operator"], "*": ["viewer"]}``. A server for one
site sees, for each account, the roles on that site plus the ``*`` roles (``roles_on``). People are
known by a pseudonym in every study table; an email address, when given, is kept only for sign in
and password resets.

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
from pathlib import Path
from typing import Any, Callable, Optional

ROLES = ("viewer", "operator", "annotator", "adjudicator", "site_admin", "admin")
ALL_SITES = "*"
# What site_admin includes on its own site, besides the administrator screens of that site.
SITE_ADMIN_INCLUDES = ("viewer", "operator", "annotator", "adjudicator")
ITERATIONS = 200_000
RESET_SECONDS = 3600
LOCK_FAILURES = 10
LOCK_WINDOW = 15 * 60
COOKIE = "parallax_session"


def _site_of(ctx: Any) -> str:
    return str(getattr(ctx.settings, "site", "") or "")


def cookie_name(ctx: Any) -> str:
    """The session cookie name of one server. Browsers share cookies between localhost ports, so two servers
    on one machine would otherwise overwrite each other's sign in; the site name keeps them apart. Sites
    served together share one sign in, so they share the cookie of the first site (``auth_scope``)."""
    scope = getattr(ctx, "auth_scope", None) or _site_of(ctx)
    site = "".join(ch if ch.isalnum() else "_" for ch in str(scope))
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


def normalise_roles(value: Any) -> dict[str, list[str]]:
    """Roles as a map from site id to roles. A plain list, as accounts made before sites existed
    hold, means those roles on every site."""
    if not value:
        return {}
    if isinstance(value, (list, tuple)):
        return {ALL_SITES: sorted(set(value))}
    return {str(site): sorted(set(rs)) for site, rs in dict(value).items() if rs}


def roles_on(user: dict[str, Any], site: str) -> list[str]:
    """The roles an account holds on one site: that site's roles plus the ones for every site.
    ``admin`` counts only for every site; given for one site it means ``site_admin`` there.
    ``site_admin`` includes viewer, operator, annotator and adjudicator."""
    m = normalise_roles(user.get("site_roles", user.get("roles")))
    out = set(m.get(ALL_SITES, []))
    for r in m.get(site, []) if site != ALL_SITES else []:
        out.add("site_admin" if r == "admin" else r)
    if "site_admin" in out:
        out.update(SITE_ADMIN_INCLUDES)
    return sorted(out)


def permitted(roles: list[str], required: tuple[str, ...], path: str, method: str) -> bool:
    """Whether roles held on the request's site allow a route that needs ``required`` (besides admin).

    ``site_admin`` may use every route of its site except account management. ``viewer`` may read
    wherever an operator may (GET, and the text search, which is a query sent as POST), but may not
    search by photo, see the watchlist or change anything.
    """
    held = set(roles)
    if "admin" in held or held & set(required):
        return True
    if "site_admin" in held and not path.startswith("/api/users"):
        return True
    reading = method in ("GET", "HEAD") or (method == "POST" and path.rstrip("/") == "/api/search")
    return "viewer" in held and reading and "operator" in required and not path.startswith(VIEWER_HIDDEN)


# Operator routes a viewer may not read: photo search, and who is watched and why.
VIEWER_HIDDEN = ("/api/search/image", "/api/watchlist")


def _check_roles(m: dict[str, list[str]]) -> dict[str, list[str]]:
    bad = sorted({r for rs in m.values() for r in rs if r not in ROLES})
    if bad or not any(m.values()):
        raise AuthError(f"Roles must be chosen from {', '.join(ROLES)}.")
    if any("admin" in rs for site, rs in m.items() if site != ALL_SITES):
        raise AuthError("admin is for every site; use site_admin for one site.")
    return m


def _roles_map(roles: Any, on: str = ALL_SITES) -> dict[str, list[str]]:
    """``roles`` given as a map, or as a list meaning those roles on site ``on``."""
    return _check_roles(normalise_roles(roles) if isinstance(roles, dict) else ({on: sorted(set(roles))} if roles else {}))


def _put_user(ctx: Any, user: dict[str, Any]) -> None:
    user["status"] = _status(user)
    user["roles"] = normalise_roles(user.get("roles"))
    ctx.store.put("user", user["pseudonym"], user, ts=user.get("created_at", time.time()), status=user["status"])


def public_user(u: dict[str, Any]) -> dict[str, Any]:
    return {"pseudonym": u["pseudonym"], "roles": normalise_roles(u.get("roles")), "status": _status(u), "email": u.get("email"),
            "google": bool(u.get("google_sub")), "created_at": u.get("created_at"), "requested_role": u.get("requested_role")}


def create_user(ctx: Any, pseudonym: str, password: str, roles: Any, email: Optional[str] = None,
                by: str = "cli", on: str = ALL_SITES) -> dict[str, Any]:
    """An active account with roles, made by an administrator or from the command line. ``roles``
    is a map from site to roles, or a list meaning those roles on site ``on`` (every site by default)."""
    p = _check_pseudonym(pseudonym)
    m = _roles_map(roles, on)
    _check_password(password)
    if ctx.store.get("user", p):
        raise AuthError(f"The pseudonym {p} is taken.")
    salt = secrets.token_bytes(16)
    user = {"pseudonym": p, "roles": m, "status": "active", "salt": salt.hex(),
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
    if requested_role not in ROLES or requested_role in ("admin", "site_admin"):
        raise AuthError("Request the viewer, operator, annotator or adjudicator role. Administrators are appointed.")
    _check_password(password)
    if ctx.store.get("user", p) or _find_by_email(ctx, email):
        raise AuthError("That pseudonym or email is already registered. Sign in, or use Forgot password.")
    salt = secrets.token_bytes(16)
    user = {"pseudonym": p, "roles": {}, "status": "pending", "salt": salt.hex(), "hash": _hash(password, salt),
            "email": email, "requested_role": requested_role, "created_at": time.time()}
    _put_user(ctx, user)
    ctx.log.append("auth.sign_up", "auth", {"pseudonym": p, "requested_role": requested_role})
    return public_user(user)


def approve(ctx: Any, admin: str, pseudonym: str, roles: Any, on: Optional[str] = None) -> dict[str, Any]:
    """Activate an account and set its roles. A map replaces all of them; a list sets the roles on
    site ``on`` and keeps the account's roles on other sites (every site when ``on`` is not given)."""
    u = ctx.store.get("user", pseudonym)
    if u is None:
        raise AuthError(f"No account {pseudonym}.")
    if isinstance(roles, dict) or on is None:
        m = _roles_map(roles, ALL_SITES)
    else:
        m = normalise_roles(u.get("roles"))
        m[on] = sorted(set(roles))
        m = _check_roles({k: v for k, v in m.items() if v})
    u.update({"roles": m, "status": "active", "approved_by": admin})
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
    here = roles_on(user, _site_of(ctx))
    session = {"pseudonym": user["pseudonym"], "expires": time.time() + hours * 3600}
    ctx.store.put("session", _sha(token), session, ts=time.time())
    ctx.log.append("auth.sign_in", "auth", {"pseudonym": user["pseudonym"], "roles": here, "how": how})
    return {"token": token, "pseudonym": user["pseudonym"], "roles": here, "site_roles": normalise_roles(user.get("roles")), "expires": session["expires"]}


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
    # Roles are read from the account on every request, for the site this server holds, so a role
    # change or a role on another site takes effect at once.
    return {**s, "roles": roles_on(u, _site_of(ctx)), "site_roles": normalise_roles(u.get("roles"))}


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
        user = {"pseudonym": pseudonym, "roles": {}, "status": "pending", "email": email, "google_sub": sub,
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
            if roles and not permitted(s["roles"], tuple(r for r in roles if r != "admin"), request.url.path, request.method):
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
    # Label releases and pipeline quality: site administrators and administrators only.
    ("/api/label/", "*", ()),
    # Alert rules and scripted test signals: site administrators and administrators only.
    ("/api/alert-rules", "*", ()),
    ("/api/alerts/test-signal", "*", ()),
    # Registering or removing a device for push, and choosing which alerts reach you, is open to every
    # role that may read alerts, viewers included. Every signed in role may open its own notification
    # choice, so the page explains itself to an annotator instead of failing.
    ("/api/alerts/push-tokens", "*", ("viewer", "operator")),
    ("/api/alerts/my-notifications", "*", ("viewer", "operator", "annotator", "adjudicator")),
    # Sites, data and jobs, and the audit log: site administrators and administrators, read only.
    ("/api/admin/", "*", ()),
    ("/api/log/verify", "*", ("operator",)),
    ("/api/search/image", "POST", ("operator",)),
    ("/api/", "*", ("operator",)),
    ("/ws", "*", ("operator",)),
    ("/metrics", "*", ("operator",)),
)


def metrics_token_ok(header: Optional[str]) -> bool:
    """Whether a request carries the scrape token as a bearer token.

    The token is PARALLAX_METRICS_TOKEN, or the first line of the file PARALLAX_METRICS_TOKEN_FILE
    names (the file Prometheus also reads). With neither set, no token opens /metrics and a signed
    in operator is still needed.
    """
    want = os.environ.get("PARALLAX_METRICS_TOKEN", "")
    path = os.environ.get("PARALLAX_METRICS_TOKEN_FILE", "")
    if not want and path:
        try:
            want = Path(path).read_text(encoding="utf-8").strip().splitlines()[0].strip()
        except (OSError, IndexError):
            want = ""
    if not want or not header or not header.lower().startswith("bearer "):
        return False
    return hmac.compare_digest(header[7:].strip().encode(), want.encode())


def allowed_roles(path: str, method: str) -> Optional[tuple[str, ...]]:
    """Roles (besides admin) allowed on a path, or None when the path needs no sign in."""
    if any(path == p or path.startswith(p) for p in OPEN_PATHS) or not (path.startswith("/api") or path in ("/ws", "/metrics")):
        return None
    for prefix, m, roles in ROUTE_ROLES:
        if path.startswith(prefix) and (m == "*" or m == method):
            return roles
    return ("operator",)
