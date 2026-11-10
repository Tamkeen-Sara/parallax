"""Local sign in with roles, for the lab network.

Accounts live in the store (kind ``user``). Passwords are never stored: only a salted PBKDF2-SHA256
hash from Python's standard library (``hashlib.pbkdf2_hmac``, 200,000 iterations), compared in
constant time. Signing in returns a random session token (``secrets.token_urlsafe``) that expires
after a set time; the store keeps only the token's SHA-256 hash. Every sign in, failure and sign
out is written to the hash-chained event log.

Roles: ``operator`` (the live desk), ``annotator`` (reviews assigned items), ``adjudicator``
(settles disagreements) and ``admin`` (everything, including the study dashboard and export).
Annotators are known by a pseudonym; the store never holds a real name.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from typing import Any, Callable, Optional

ROLES = ("operator", "annotator", "adjudicator", "admin")
ITERATIONS = 200_000
SESSION_SECONDS = 12 * 3600


class AuthError(RuntimeError):
    pass


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS).hex()


def create_user(ctx: Any, pseudonym: str, password: str, roles: list[str]) -> dict[str, Any]:
    if not pseudonym.strip() or " " in pseudonym:
        raise AuthError("a pseudonym is one word, such as ann03; never a real name")
    bad = [r for r in roles if r not in ROLES]
    if bad or not roles:
        raise AuthError(f"roles must be chosen from {ROLES}")
    if len(password) < 10:
        raise AuthError("a password needs at least 10 characters")
    salt = secrets.token_bytes(16)
    user = {"pseudonym": pseudonym, "roles": sorted(set(roles)), "salt": salt.hex(), "hash": _hash(password, salt),
            "created_at": time.time(), "active": True}
    ctx.store.put("user", pseudonym, user, ts=user["created_at"])
    ctx.log.append("auth.user_created", "auth", {"pseudonym": pseudonym, "roles": user["roles"]})
    return {"pseudonym": pseudonym, "roles": user["roles"]}


def sign_in(ctx: Any, pseudonym: str, password: str) -> dict[str, Any]:
    user = ctx.store.get("user", pseudonym)
    ok = bool(user and user.get("active")) and hmac.compare_digest(
        _hash(password, bytes.fromhex(user["salt"])), user["hash"]) if user else False
    if not ok:
        ctx.log.append("auth.sign_in_failed", "auth", {"pseudonym": pseudonym})
        raise AuthError("unknown pseudonym or wrong password")
    token = secrets.token_urlsafe(32)
    session = {"pseudonym": pseudonym, "roles": user["roles"], "expires": time.time() + SESSION_SECONDS}
    ctx.store.put("session", hashlib.sha256(token.encode()).hexdigest(), session, ts=time.time())
    ctx.log.append("auth.sign_in", "auth", {"pseudonym": pseudonym, "roles": user["roles"]})
    return {"token": token, "pseudonym": pseudonym, "roles": user["roles"], "expires": session["expires"]}


def session_for(ctx: Any, token: Optional[str]) -> Optional[dict[str, Any]]:
    if not token:
        return None
    s = ctx.store.get("session", hashlib.sha256(token.encode()).hexdigest())
    if not s or s["expires"] < time.time():
        return None
    return s


def sign_out(ctx: Any, token: str) -> None:
    key = hashlib.sha256(token.encode()).hexdigest()
    s = ctx.store.get("session", key)
    if s:
        ctx.store.put("session", key, {**s, "expires": 0}, ts=time.time())
        ctx.log.append("auth.sign_out", "auth", {"pseudonym": s["pseudonym"]})


def requirer(ctx: Any) -> Callable[..., Any]:
    """A FastAPI dependency factory: ``Depends(require("admin", "adjudicator"))``."""
    from fastapi import Header, HTTPException

    def require(*roles: str) -> Callable[..., dict[str, Any]]:
        def dep(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
            token = authorization.split(" ", 1)[1] if authorization and authorization.lower().startswith("bearer ") else None
            s = session_for(ctx, token)
            if s is None:
                raise HTTPException(status_code=401, detail="Sign in first. Your session may have expired.")
            if roles and not ({"admin", *roles} & set(s["roles"])):
                raise HTTPException(status_code=403, detail=f"This needs one of the roles {sorted(roles)}.")
            return s
        return dep

    return require
