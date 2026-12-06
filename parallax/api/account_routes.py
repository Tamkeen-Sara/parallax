"""Account endpoints: sign up, sign in, Google sign in, password reset, and user administration.

Public, under ``/api/auth``:

* ``GET /auth/config``: what the sign in page should offer (Google, sign up, how resets arrive)
* ``POST /auth/signup``: request an account; it waits for an administrator
* ``POST /auth/login``: pseudonym or email and password; sets the session cookie
* ``POST /auth/google``: a Google ID token from the Google sign in button
* ``POST /auth/forgot`` and ``POST /auth/reset``: password reset by a one-time link
* ``POST /auth/logout`` and ``GET /auth/me``

Administrators, under ``/api/users``: list accounts, approve with roles, change roles, disable or
enable, see open reset requests and issue a reset link.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Body, Cookie, Depends, Header, HTTPException
from fastapi.responses import JSONResponse

from parallax.api import auth as A


def account_router(ctx: Any) -> APIRouter:
    router = APIRouter(prefix="/api")
    require = A.requirer(ctx)

    def fail(e: Exception, code: int = 400) -> HTTPException:
        return HTTPException(status_code=code, detail=str(e))

    def with_cookie(session: dict[str, Any]) -> JSONResponse:
        res = JSONResponse(session)
        res.set_cookie(A.cookie_name(ctx), session["token"], httponly=True, samesite="strict",
                       max_age=int(session["expires"] - __import__("time").time()), path="/")
        return res

    @router.get("/auth/config")
    def config() -> dict[str, Any]:
        cfg = ctx.settings.auth
        return {"google_client_id": cfg.google_client_id or None, "allow_signup": cfg.allow_signup,
                "reset_delivery": "email" if A._smtp_ready() else "admin", "required": cfg.required,
                "allowed_email_domains": cfg.allowed_email_domains, "roles": list(A.ROLES)}

    @router.post("/auth/signup")
    def signup(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            u = A.sign_up(ctx, str(body.get("pseudonym", "")), str(body.get("email", "")), str(body.get("password", "")),
                          str(body.get("requested_role", "operator")))
        except A.AuthError as e:
            raise fail(e)
        return {"pseudonym": u["pseudonym"], "status": u["status"],
                "message": "Your request is in. An administrator will approve it and choose your role."}

    @router.post("/auth/login")
    def login(body: dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            s = A.sign_in(ctx, str(body.get("pseudonym") or body.get("identifier") or ""), str(body.get("password", "")))
        except A.AuthError as e:
            raise fail(e, 401)
        return with_cookie(s)

    @router.post("/auth/google")
    def google(body: dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            s = A.google_sign_in(ctx, str(body.get("credential", "")))
        except A.AuthError as e:
            raise fail(e, 401)
        return with_cookie(s)

    @router.post("/auth/forgot")
    def forgot(body: dict[str, Any] = Body(...)) -> dict[str, str]:
        return A.request_reset(ctx, str(body.get("identifier", "")))

    @router.post("/auth/reset")
    def reset(body: dict[str, Any] = Body(...)) -> dict[str, str]:
        try:
            A.reset_password(ctx, str(body.get("token", "")), str(body.get("password", "")))
        except A.AuthError as e:
            raise fail(e)
        return {"message": "Your password is changed. Sign in with the new one."}

    @router.post("/auth/logout")
    def logout(authorization: Optional[str] = Header(default=None),
               parallax_session: Optional[str] = Cookie(default=None)) -> JSONResponse:
        token = A.token_from(authorization, parallax_session)
        if token:
            A.sign_out(ctx, token)
        res = JSONResponse({"ok": True})
        res.delete_cookie(A.cookie_name(ctx), path="/")
        return res

    @router.get("/auth/me")
    def me(user: dict[str, Any] = Depends(require())) -> dict[str, Any]:
        return {"pseudonym": user["pseudonym"], "roles": user["roles"], "site": ctx.settings.site, "site_roles": user.get("site_roles", {})}

    @router.get("/users")
    def users(user: dict[str, Any] = Depends(require("admin"))) -> list[dict[str, Any]]:
        return sorted((A.public_user(u) for u in ctx.store.query("user", limit=100_000)), key=lambda u: (u["status"] != "pending", u["pseudonym"]))

    @router.post("/users")
    def create(body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        try:
            roles = body.get("roles") or []
            return A.create_user(ctx, str(body.get("pseudonym", "")), str(body.get("password", "")), roles if isinstance(roles, dict) else list(roles),
                                 body.get("email"), by=user["pseudonym"], on=str(body.get("site") or A.ALL_SITES))
        except A.AuthError as e:
            raise fail(e)

    @router.post("/users/{pseudonym}/roles")
    def roles(pseudonym: str, body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        try:
            roles = body.get("roles") or []
            return A.approve(ctx, user["pseudonym"], pseudonym, roles if isinstance(roles, dict) else list(roles), body.get("site"))
        except A.AuthError as e:
            raise fail(e)

    @router.post("/users/{pseudonym}/status")
    def status(pseudonym: str, body: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require("admin"))) -> dict[str, Any]:
        try:
            return A.set_status(ctx, user["pseudonym"], pseudonym, str(body.get("status", "")))
        except A.AuthError as e:
            raise fail(e)

    @router.get("/users/resets")
    def resets(user: dict[str, Any] = Depends(require("admin"))) -> list[dict[str, Any]]:
        return ctx.store.query("reset_request", status="open", limit=500)

    @router.post("/users/{pseudonym}/reset-link")
    def reset_link(pseudonym: str, user: dict[str, Any] = Depends(require("admin"))) -> dict[str, str]:
        try:
            link = A.issue_reset(ctx, pseudonym, user["pseudonym"])
        except A.AuthError as e:
            raise fail(e)
        return {"link": link, "note": "Give this link to the person yourself. It works once, for one hour."}

    return router
