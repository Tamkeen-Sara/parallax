"""The ``parallax`` command.

    parallax serve                 live pipeline plus API plus web app
    parallax demo run              headless end-to-end run with a summary
    parallax data ...              data pipeline
    parallax train ...             training pipeline (local or Kaggle)
    parallax bundle ...            model bundles and the registry
    parallax eval ...              evaluation suites and the release gate
    parallax db ...                schema revision of the store (SQLite or PostgreSQL)
    parallax kaggle ...            run any notebook on Kaggle; publish derived public datasets
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Optional

import typer

from parallax.cli.bundle_cmd import bundle_app
from parallax.cli.annotate_cmd import annotate_app
from parallax.cli.campus_cmd import campus_app
from parallax.cli.data_cmd import data_app
from parallax.cli.eval_cmd import eval_app
from parallax.cli.kaggle_cmd import kaggle_app
from parallax.cli.train_cmd import train_app
from parallax.cli.users_cmd import users_app
from parallax.cli.ops_cmd import ops_app
from parallax.cli.spatial_cmd import spatial_app

warnings.filterwarnings("ignore", category=FutureWarning)

# API keys for development live in a git-ignored .env file at the repository root (see
# .env.example). Variables already set in the environment win, so CI and production inject their
# own secrets unchanged.
try:
    from dotenv import load_dotenv

    load_dotenv(Path.cwd() / ".env", override=False)
except ImportError:  # pragma: no cover
    pass

app = typer.Typer(help="Parallax: an automated agentic platform for campus surveillance and person search.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(train_app, name="train")
app.add_typer(bundle_app, name="bundle")
app.add_typer(eval_app, name="eval")
app.add_typer(annotate_app, name="annotate")
app.add_typer(campus_app, name="campus")
app.add_typer(users_app, name="users")
app.add_typer(ops_app, name="ops")
app.add_typer(kaggle_app, name="kaggle")
app.add_typer(spatial_app, name="spatial")
demo_app = typer.Typer(help="Synthetic demo footage, site calibration and a headless end-to-end run.", no_args_is_help=True)
reid_app = typer.Typer(help="Module 2 utilities.", no_args_is_help=True)
case_app = typer.Typer(help="Agent cases.", no_args_is_help=True)
log_app = typer.Typer(help="The hash-chained event log.", no_args_is_help=True)
db_app = typer.Typer(help="The store database: schema revision and migrations.", no_args_is_help=True)
app.add_typer(demo_app, name="demo")
app.add_typer(reid_app, name="reid")
app.add_typer(case_app, name="case")
app.add_typer(log_app, name="log")
app.add_typer(db_app, name="db")

SITE = typer.Option("configs/sites/demo.yaml", "--site", "-s", help="Site configuration file")


@app.command()
def serve(
    sites: list[str] = typer.Option(["configs/sites/demo.yaml"], "--site", "-s", help="Site configuration file; repeat to serve several sites together (the first holds the accounts)"),
    host: str = typer.Option("0.0.0.0", help="Interface to bind"),
    port: int = typer.Option(8000, help="Port"),
    reset: bool = typer.Option(False, "--reset/--no-reset", help="Start every site from an empty store (the registry and accounts are kept). Off by default: a restart keeps every identity and carries on."),
    live: bool = typer.Option(True, help="Start the live pipeline on startup"),
    speed: float = typer.Option(1.0, help="Playback speed for recorded footage"),
    build: str = typer.Option("", "--build", help="research (any bundle allowed for research) or product (product-tagged bundles only); default from the site file"),
) -> None:
    """Run the live pipeline, the API and the web application for one site or several."""
    import uvicorn

    from parallax.api.multisite import create_multisite_app
    from parallax.core.bundle import BundleError
    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.demo.run import calibrate_site, ensure_footage, reset_store

    if build and build not in ("research", "product"):
        typer.secho("--build must be research or product", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    contexts = []
    for site in sites:
        settings = load_settings(site)
        if live:
            # Only the live pipeline reads footage; serving a store without it, or a site of records only, needs none.
            ensure_footage(settings)
        if settings.reid.site_calibration and not Path(settings.reid.site_calibration).exists():
            typer.echo(f"No site calibration yet for {settings.site}; calibrating Module 2 on the first recording day.")
            calibrate_site(site)
        if reset:
            reset_store(settings)
        settings.live.speed = speed
        if build:
            settings.build = build  # type: ignore[assignment]
        contexts.append(Context.from_settings(settings))
    try:
        app_ = create_multisite_app(contexts, start_live=live)
    except (BundleError, ValueError) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3)
    for ctx in contexts:
        s = ctx.settings
        typer.echo(f"Site {s.site}: {s.build} build, {s.data_class} data, {len(s.cameras)} recordings")
    typer.echo(f"Parallax on http://{host}:{port}  (add ?site=<site id> to choose a site; the first is the default)")
    uvicorn.run(app_, host=host, port=port, log_level="warning")


@app.command("reset")
def reset_cmd(site: str = SITE, yes: bool = typer.Option(False, "--yes", help="Do not ask for confirmation")) -> None:
    """Delete the site's identities, tracklets, cases, evidence and event log. Accounts are kept."""
    from parallax.core.config import load_settings
    from parallax.demo.run import reset_store

    settings = load_settings(site)
    if not yes and not typer.confirm(f"This deletes every identity, case and event of site '{settings.site}'. Continue?", default=False):
        typer.echo("Nothing changed.")
        raise typer.Exit(code=1)
    reset_store(settings)
    typer.echo(f"Site '{settings.site}' reset.")


@demo_app.command("footage")
def demo_footage(out: str = typer.Option("data/demo/videos", help="Output folder")) -> None:
    """Render the synthetic multi-camera, two-day footage with ground truth."""
    from parallax.demo.synthetic import generate

    for m in generate(out):
        typer.echo(f"{m['camera_id']} day {m['day']}: {m['source']}")


@demo_app.command("classes")
def demo_classes(site: str = typer.Option("configs/sites/demo_classes.yaml", help="Site file of the synthetic classes site"),
                 week: str = typer.Option("2026-11-30", help="Monday of the synthetic week, on the timetable's clock"),
                 seed: int = typer.Option(7, help="Seed of the random generator")) -> None:
    """Write an invented week of classes (timetable, room map and behaviour records) for the classes screen."""
    from pathlib import Path

    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.demo.classes import build
    from parallax.demo.run import reset_store

    settings = load_settings(site)
    if not settings.analytics.synthetic:
        typer.echo(f"{site} does not set analytics.synthetic: true, so invented records will not be written into it.")
        raise typer.Exit(code=1)
    reset_store(settings)
    counts = build(Context.from_settings(settings), Path(settings.timetable.timetable_file or "data/demo_classes/timetable.csv").parent, week, seed)
    typer.echo(f"Site '{settings.site}': " + ", ".join(f"{n} {k}" for k, n in counts.items()) + " (all synthetic)")


@demo_app.command("run")
def demo_run(site: str = SITE, reset: bool = True) -> None:
    """Run every tier headless over the site footage, then print and save a summary."""
    from parallax.core.config import load_settings
    from parallax.demo.run import run_demo, save_report, summary_text

    res = run_demo(site, reset)
    typer.echo(summary_text(res))
    # Each site keeps its report beside its own event log, so runs on different sites do not overwrite each other.
    report = Path(load_settings(site).store.eventlog_path).parent / "report.json"
    typer.echo(f"Report: {save_report(res, str(report))}")


@reid_app.command("calibrate")
def reid_calibrate(site: str = SITE, days: int = typer.Option(1, help="Number of leading recording days used for calibration"), out: Optional[str] = None) -> None:
    """Calibrate Module 2 thresholds on labelled footage from the first recording days."""
    from parallax.demo.run import calibrate_site

    cal = calibrate_site(site, days, out)
    typer.echo(json.dumps(cal, indent=2))


@app.command()
def ask(question: str, site: str = SITE) -> None:
    """Ask the agent a question about what is already in the store."""
    from parallax.core.context import Context
    from parallax.live.runtime import Runtime

    ctx = Context.load(site)
    rt = Runtime(ctx)
    case = rt.ask(question)
    typer.echo(f"Verdict: {case.verdict.value if case.verdict else None} (model {case.model}, {case.rounds} rounds)")
    for s in case.explanation:
        typer.echo(f"- {s['text']} {s['claim_ids']}")
    for n in case.guardrail_notes:
        typer.echo(f"  guardrail: {n}")


@case_app.command("replay")
def case_replay(case_id: str, site: str = SITE) -> None:
    """Replay a case from the hash-chained log and check the verdict is reproduced."""
    from parallax.core.context import Context
    from parallax.orchestrator.replay import replay_case

    typer.echo(json.dumps(replay_case(Context.load(site), case_id), indent=2))


@case_app.command("list")
def case_list(site: str = SITE) -> None:
    from parallax.core.context import Context

    for c in Context.load(site).store.query("case"):
        typer.echo(f"{c['case_id']}  {c['origin']:8s}  {c['verdict']}  {c.get('question') or c.get('event_id')}")


@log_app.command("verify")
def log_verify(site: str = SITE) -> None:
    """Recompute the hash chain of the event log."""
    from parallax.core.context import Context

    typer.echo(json.dumps(Context.load(site).log.verify(), indent=2))


@log_app.command("archive")
def log_archive(site: str = SITE, reason: str = typer.Option(..., "--reason", help="Why the chain is closed, for example where it broke")) -> None:
    """Close the site's event log unchanged under a new name and start a new chain that names it."""
    from parallax.core.config import load_settings
    from parallax.core.eventlog import EventLog

    rec = EventLog(load_settings(site).store.eventlog_path).archive(reason)
    typer.echo(json.dumps(rec["payload"], indent=2))


@log_app.command("digest")
def log_digest(site: str = SITE) -> None:
    """Fingerprint of the site's identities and events; two replay runs of the same footage print the same values."""
    from parallax.core.context import Context
    from parallax.live.digest import run_digest

    typer.echo(json.dumps(run_digest(Context.load(site).store), indent=2))


def _open_store(site: str):
    from parallax.core.config import load_settings
    from parallax.core.store import Store

    settings = load_settings(site)
    return settings, Store(settings.store.url, settings.store.evidence_dir, site_id=settings.site)


@db_app.command("upgrade")
def db_upgrade(site: str = SITE) -> None:
    """Bring the site's store to the newest schema revision. Opening a store does this too; this
    command does it ahead of time, for example before a server starts on a new PostgreSQL database."""
    from parallax.core.migrations import HEAD

    settings, store = _open_store(site)
    moved = f", {store.migrated} rows moved to site {settings.site}" if store.migrated else ""
    typer.echo(f"Store of site {settings.site} ({store.engine.dialect.name}) is at revision {store.schema_revision()} (newest {HEAD}){moved}.")
    store.engine.dispose()


@db_app.command("current")
def db_current(site: str = SITE) -> None:
    """Print the schema revision of the site's store without changing anything."""
    from sqlalchemy import create_engine, inspect, text

    from parallax.core.config import load_settings
    from parallax.core.migrations import HEAD
    from parallax.core.store import _engine_url

    settings = load_settings(site)
    url = settings.store.url
    if url.startswith("sqlite:///") and not Path(url[len("sqlite:///"):]).exists():
        typer.echo(f"Store of site {settings.site}: no database yet (newest revision {HEAD}).")
        return
    engine = create_engine(_engine_url(url))
    with engine.connect() as conn:
        tables = inspect(conn).get_table_names()
        rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar() if "alembic_version" in tables else None
    engine.dispose()
    if rev is None:
        state = "made before migrations; the next open stamps and upgrades it" if "docs" in tables else "empty"
        typer.echo(f"Store of site {settings.site} ({engine.dialect.name}): {state} (newest revision {HEAD}).")
    else:
        typer.echo(f"Store of site {settings.site} ({engine.dialect.name}): revision {rev}{'' if rev == HEAD else f', behind the newest {HEAD}'}.")


if __name__ == "__main__":
    app()
