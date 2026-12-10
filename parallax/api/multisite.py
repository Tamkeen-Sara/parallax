"""Several sites served by one server.

Each site keeps its own complete application (``create_app``): its own store rows, runtime, event
log and evidence. A small front door in front of them sends every request to one site:

1. the ``site`` query parameter, which every API route takes;
2. otherwise the ``parallax_site`` cookie, which the web app sets when the operator switches site,
   so plain links to images and clips follow the chosen site too;
3. otherwise the first site.

Accounts are shared: every site reads them from the first site's store and uses its sign in
cookie, and each site's own application checks the roles the account holds on that site. A site an
account has no role on answers 403, so an operator of one site sees nothing of another.
``GET /api/sites`` lists the sites the caller holds a role on.
"""

from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

from parallax.api import auth as A
from parallax.core import sitetime
from parallax.core.context import Context

SITE_COOKIE = "parallax_site"


def _requested_site(scope: dict[str, Any]) -> Optional[str]:
    qs = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
    if qs.get("site"):
        return qs["site"][0]
    for name, value in scope.get("headers") or []:
        if name == b"cookie":
            jar = SimpleCookie()
            try:
                jar.load(value.decode("latin-1"))
            except Exception:  # a malformed cookie header names no site
                return None
            if SITE_COOKIE in jar:
                return jar[SITE_COOKIE].value
    return None


def records_only(ctx: Context) -> bool:
    """A site whose cameras have no footage (every source is ``synthetic``), such as the invented week
    of classes. It serves stored records and never starts a live pipeline. The site loader resolves
    the word against the site file's folder, so the name is compared."""
    return bool(ctx.settings.cameras) and all(Path(c.source).name == "synthetic" for c in ctx.settings.cameras)


def create_multisite_app(contexts: list[Context], start_live: bool = True) -> Starlette:
    """One server for every site in ``contexts``; the first is the home of the accounts. With
    ``start_live`` every site that has footage plays it; a records-only site never does."""
    from parallax.api.app import create_app

    if not contexts:
        raise ValueError("serve at least one site")
    ids = [c.settings.site for c in contexts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"two site files use the same site id: {sorted(i for i in ids if ids.count(i) > 1)}")
    home = contexts[0]
    for ctx in contexts:
        ctx.auth_scope = home.settings.site
        if ctx is not home:
            ctx.store.accounts = home.store
    apps = {c.settings.site: create_app(c, start_live=start_live and not records_only(c)) for c in contexts}
    by_id = {c.settings.site: c for c in contexts}

    async def dispatch(scope: dict[str, Any], receive: Any, send: Any) -> None:
        wanted = _requested_site(scope)
        site = wanted if wanted is not None else home.settings.site
        target = apps.get(site)
        if target is None:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 4404})
                return
            await JSONResponse({"detail": f"No site {site!r} on this server."}, status_code=404)(scope, receive, send)
            return
        # Wall-clock readings in this request (claim texts, clip labels, dates) use the site's own zone.
        token = sitetime.bind(by_id[site].settings.timezone)
        try:
            await target(scope, receive, send)
        finally:
            sitetime.unbind(token)

    def sites(request: Request) -> JSONResponse:
        """The sites served here that the caller holds a role on, with those roles."""
        out = []
        token = A.token_from(request.headers.get("authorization"), request.cookies.get(A.cookie_name(home)))
        session = A.session_for(home, token)
        for sid, ctx in by_id.items():
            required = ctx.settings.auth.required
            roles = A.roles_on({"roles": session["site_roles"]}, sid) if session else []
            if required and not roles:
                continue
            out.append({"site_id": sid, "data_class": ctx.settings.data_class, "cameras": len(ctx.settings.cameras),
                        "timezone": ctx.settings.timezone, "roles": roles, "home": ctx is home})
        if not out and any(c.settings.auth.required for c in contexts) and session is None:
            return JSONResponse({"detail": "Sign in first. Your session may have expired."}, status_code=401)
        return JSONResponse(out)

    @asynccontextmanager
    async def lifespan(_: Starlette):
        # Start and stop every site's application, which starts and stops its live pipeline.
        async with AsyncExitStack() as stack:
            for app in apps.values():
                await stack.enter_async_context(app.router.lifespan_context(app))
            yield

    front = Starlette(routes=[Route("/api/sites", sites, methods=["GET"]), Mount("", app=dispatch)], lifespan=lifespan)
    front.state.apps = apps
    front.state.contexts = by_id
    return front
