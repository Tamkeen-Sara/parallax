"""``parallax ops``: nightly jobs, retention, snapshots and restore."""

from __future__ import annotations

from pathlib import Path

import typer

ops_app = typer.Typer(help="Operations: nightly jobs, retention, store snapshots and restore.", no_args_is_help=True)
DEFAULT_SITE = "configs/sites/campus.yaml"
CONFIG = Path("configs/ops/nightly.yaml")


def _ctx(site: str):
    from parallax.cli.data_cmd import load_context

    return load_context(site)


@ops_app.command("nightly")
def nightly(config: Path = typer.Option(CONFIG, "--config"), site: str = typer.Option(DEFAULT_SITE, "--site"),
            schedule_at: str = typer.Option("", "--schedule-at", help="HH:MM to run every day instead of once")) -> None:
    """Run the nightly jobs once, or every day at a set time."""
    from parallax.ops.nightly import load_config, run_nightly, schedule

    cfg = load_config(config)
    ctx = _ctx(site)
    if schedule_at:
        typer.echo(f"running {cfg.get('jobs')} every day at {schedule_at}")
        schedule(cfg, ctx, schedule_at)
        return
    failed = 0
    for r in run_nightly(cfg, ctx):
        typer.echo(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['job']:<10} {r['seconds']:>7.1f} s  {r.get('result', r.get('error'))}")
        failed += not r["ok"]
    if failed:
        raise typer.Exit(code=1)


@ops_app.command("retention")
def retention(config: Path = typer.Option(CONFIG, "--config"), site: str = typer.Option(DEFAULT_SITE, "--site"),
              dry_run: bool = typer.Option(False, "--dry-run", help="Count what would be deleted, delete nothing")) -> None:
    """Delete old working files by the config's rules. Refuses any rule under the footage root."""
    from parallax.ops.nightly import load_config
    from parallax.ops.retention import RetentionError, run_retention

    cfg = load_config(config)
    try:
        r = run_retention(cfg.get("retention") or [], [cfg["footage_root"]] if cfg.get("footage_root") else [], _ctx(site), dry_run)
    except RetentionError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"{'would delete' if dry_run else 'deleted'} {r['deleted']} files ({r['bytes_freed'] / 1e6:.1f} MB), "
               f"kept {r['kept_referenced']} still referenced")


@ops_app.command("snapshot")
def snapshot(out: Path = typer.Option(Path("runs/work/snapshots"), "--out"), keep: int = typer.Option(7, "--keep"),
             site: str = typer.Option(DEFAULT_SITE, "--site")) -> None:
    """Take a consistent snapshot of the store and the event log."""
    from parallax.ops.snapshot import take_snapshot

    ctx = _ctx(site)
    typer.echo(f"snapshot written to {take_snapshot(ctx.settings, out, keep, ctx)}")


@ops_app.command("restore")
def restore(snapshot: Path = typer.Argument(..., help="A snapshot folder"), site: str = typer.Option(DEFAULT_SITE, "--site")) -> None:
    """Restore a snapshot over the store and the event log. Stop the server first."""
    from parallax.core.config import load_settings
    from parallax.ops.snapshot import SnapshotError, restore_snapshot

    try:
        r = restore_snapshot(load_settings(site), snapshot)
    except SnapshotError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"restored {r['restored']}; event log chain {'verifies' if r['log_ok'] else 'DOES NOT verify'}")
