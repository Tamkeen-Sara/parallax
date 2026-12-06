"""``parallax users``: accounts from the command line, mainly to create the first administrator."""

from __future__ import annotations

import os

import typer

users_app = typer.Typer(help="Accounts: create, list, approve, disable and reset.", no_args_is_help=True)
DEFAULT_SITE = "configs/sites/demo.yaml"


def _ctx(site: str):
    from parallax.cli.data_cmd import load_context

    return load_context(site)


@users_app.command("add")
def add(
    pseudonym: str = typer.Option(..., "--pseudonym", help="One word such as ann03; never a real name"),
    roles: str = typer.Option("operator", "--roles", help="Comma separated: viewer, operator, annotator, adjudicator, site_admin, admin"),
    email: str = typer.Option("", "--email", help="Optional; used only for sign in and password resets"),
    password_env: str = typer.Option("PARALLAX_NEW_PASSWORD", "--password-env", help="Environment variable holding the password"),
    on: str = typer.Option("*", "--on", help="Site id the roles apply to, such as meva_a; * means every site"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Create an active account. The password is read from an environment variable, never the command line."""
    from parallax.api.auth import AuthError, create_user

    try:
        u = create_user(_ctx(site), pseudonym, os.environ.get(password_env, ""), [r.strip() for r in roles.split(",") if r.strip()],
                        email or None, on=on)
    except AuthError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"account {u['pseudonym']} with roles {u['roles']}")


@users_app.command("list")
def list_users(site: str = typer.Option(DEFAULT_SITE, "--site")) -> None:
    """List accounts, pending ones first."""
    from parallax.api.auth import public_user

    rows = sorted((public_user(u) for u in _ctx(site).store.query("user", limit=100_000)), key=lambda u: (u["status"] != "pending", u["pseudonym"]))
    for u in rows:
        extra = f" requested {u['requested_role']}" if u["status"] == "pending" else ""
        roles = "; ".join(f"{site_id}: {','.join(rs)}" for site_id, rs in sorted(u["roles"].items())) or "-"
        typer.echo(f"  {u['pseudonym']:<20} {u['status']:<9} {roles:<40}{extra}")


@users_app.command("approve")
def approve(
    pseudonym: str = typer.Argument(...),
    roles: str = typer.Option(..., "--roles", help="Comma separated: viewer, operator, annotator, adjudicator, site_admin, admin"),
    on: str = typer.Option("", "--on", help="Set the roles on this site id only, keeping other sites; empty replaces all roles with these on every site"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Approve a pending account (or change an account's roles)."""
    from parallax.api.auth import AuthError, approve as do_approve

    try:
        u = do_approve(_ctx(site), "cli", pseudonym, [r.strip() for r in roles.split(",") if r.strip()], on or None)
    except AuthError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"{u['pseudonym']} is {u['status']} with roles {u['roles']}")


@users_app.command("reset-link")
def reset_link(pseudonym: str = typer.Argument(...), site: str = typer.Option(DEFAULT_SITE, "--site")) -> None:
    """Print a one-time password reset link to hand to the person."""
    from parallax.api.auth import AuthError, issue_reset

    try:
        typer.echo(issue_reset(_ctx(site), pseudonym, "cli"))
    except AuthError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
