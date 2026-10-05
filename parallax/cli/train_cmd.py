"""``parallax train ...``: run training locally or on Kaggle and bring the bundle into the registry.

Mounted by the main CLI with ``app.add_typer(train_app, name="train")``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from parallax.cli.bundle_cmd import DEFAULT_SITE, load_context

train_app = typer.Typer(help="Train models locally or on Kaggle and import the resulting bundle.", no_args_is_help=True)


def _overrides(sets: Optional[list[str]], smoke: bool) -> dict:
    from parallax.pipelines.training.config import parse_override

    out = dict(parse_override(s) for s in (sets or []))
    if smoke:
        out["smoke"] = True
    return out


def _kaggle_error(e: Exception) -> None:
    typer.echo(f"error: {e}", err=True)
    raise typer.Exit(code=1)


def _print_status(st: str, elapsed: float) -> None:
    typer.echo(f"[{elapsed / 60:6.1f} min] status: {st}")


@train_app.command("run")
def run_cmd(
    config: Path = typer.Option(..., "--config", help="Training YAML, for example configs/training/reid_clip.yaml"),
    backend: str = typer.Option("local", "--backend", help="local or kaggle"),
    smoke: bool = typer.Option(False, "--smoke", help="Cap epochs, steps and evaluation size"),
    sets: Optional[list[str]] = typer.Option(None, "--set", help="Override a config value, for example --set epochs=5"),
    slug: Optional[str] = typer.Option(None, "--slug", help="Kaggle kernel owner/name (kaggle backend; defaults to kaggle.slug in the config)"),
    do_import: bool = typer.Option(True, "--import/--no-import", help="Import the bundle into the registry when done"),
    poll_seconds: float = typer.Option(60.0, "--poll-seconds"),
    timeout_hours: float = typer.Option(12.0, "--timeout-hours"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
    sync_code: bool = typer.Option(True, "--sync-code/--no-sync-code", help="Kaggle backend: upload the local code to kaggle.code_dataset first"),
) -> None:
    """Train with the given config and (by default) stage the bundle in the registry."""
    overrides = _overrides(sets, smoke)
    if backend == "local":
        from parallax.pipelines.training.runner import record_training_run, run_training

        try:
            result = run_training(config, overrides)
        except NotImplementedError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(code=2)
        ctx = load_context(site)
        extra = {}
        if do_import:
            res = ctx.registry.import_bundle(result.bundle_path, note=f"local training run {result.run_id}")
            ctx.log.append("bundle_imported", actor="trainer", payload={"source": result.bundle_path, "run_id": result.run_id, **res})
            extra["imported"] = res
            typer.echo(f"staged {res['key']} version {res['version']}")
        record_training_run(ctx, result, backend="local", extra=extra)
        typer.echo(json.dumps({"bundle": result.bundle_path, "metrics": result.metrics, "timings": result.timings}, indent=2))
        return
    if backend != "kaggle":
        raise typer.BadParameter("backend must be local or kaggle")
    from parallax.pipelines.training import kaggle as kg
    from parallax.pipelines.training.config import load_config

    cfg = load_config(config)
    slug = slug or cfg.kaggle.slug
    if not slug:
        raise typer.BadParameter("give --slug owner/kernel-name or set kaggle.slug in the config")
    ctx = load_context(site) if do_import else None
    try:
        out = kg.run_remote(
            config,
            slug,
            enable_gpu=cfg.kaggle.enable_gpu,
            enable_internet=cfg.kaggle.enable_internet,
            registry=ctx.registry if ctx else None,
            log=ctx.log if ctx else None,
            poll_seconds=poll_seconds,
            timeout=timeout_hours * 3600,
            on_status=_print_status,
            overrides=overrides,
            sync_code=sync_code,
        )
    except kg.KaggleError as e:
        _kaggle_error(e)
    typer.echo(json.dumps({k: v for k, v in out.items() if k != "push"}, indent=2, default=str))


@train_app.command("kaggle-push")
def kaggle_push_cmd(
    slug: str = typer.Option(..., "--slug", help="owner/kernel-name"),
    config: Path = typer.Option(Path("configs/training/reid_clip.yaml"), "--config"),
    datasets: Optional[list[str]] = typer.Option(None, "--dataset", help="Kaggle dataset slug to attach; repeatable; defaults to kaggle.dataset_sources"),
    competitions: Optional[list[str]] = typer.Option(None, "--competition", help="Competition slug to attach; repeatable"),
    gpu: bool = typer.Option(True, "--gpu/--no-gpu"),
    internet: bool = typer.Option(True, "--internet/--no-internet"),
    smoke: bool = typer.Option(False, "--smoke"),
    sets: Optional[list[str]] = typer.Option(None, "--set"),
    hf_repo: str = typer.Option("", "--hf-repo", help="Optional Hugging Face repo the notebook uploads the bundle to"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Write the kernel folder but do not push"),
    sync_code: bool = typer.Option(True, "--sync-code/--no-sync-code", help="Upload the local code to kaggle.code_dataset first"),
) -> None:
    """Push the training notebook with the config embedded."""
    from parallax.pipelines.training import kaggle as kg

    try:
        if sync_code and not dry_run:
            code = kg.sync_code_for(config, kg.KaggleCLI())
            if code:
                typer.echo(f"code: {code['build']['wheel']} from commit {code['build']['commit']} to {code['dataset']}")
        res = kg.push(config, slug, datasets or None, competitions or None, gpu, internet, hf_repo=hf_repo, dry_run=dry_run, overrides=_overrides(sets, smoke))
    except kg.KaggleError as e:
        _kaggle_error(e)
    typer.echo(f"kernel folder: {res['folder']}")
    typer.echo(f"config hash: {res['config_hash']}")
    if res["output"]:
        typer.echo(res["output"])
    if not dry_run:
        typer.echo(f"follow it with: parallax train kaggle-status --slug {slug} --wait")


@train_app.command("kaggle-status")
def kaggle_status_cmd(
    slug: str = typer.Option(..., "--slug"),
    wait: bool = typer.Option(False, "--wait", help="Poll until the run completes or fails"),
    poll_seconds: float = typer.Option(60.0, "--poll-seconds"),
    timeout_hours: float = typer.Option(12.0, "--timeout-hours"),
) -> None:
    """Show (or wait for) the status of a pushed kernel."""
    from parallax.pipelines.training import kaggle as kg

    try:
        if wait:
            st = kg.wait(slug, poll_seconds, timeout_hours * 3600, on_status=_print_status)
        else:
            st = kg.status(slug)
    except kg.KaggleError as e:
        _kaggle_error(e)
    typer.echo(st)


@train_app.command("kaggle-pull")
def kaggle_pull_cmd(
    slug: str = typer.Option(..., "--slug"),
    out: Optional[Path] = typer.Option(None, "--out", help="Download folder; defaults to runs/kaggle/<owner>__<kernel>/output"),
    do_import: bool = typer.Option(True, "--import/--no-import", help="Import the bundle into the registry"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Download a finished kernel's output, find the bundle and stage it."""
    from parallax.pipelines.training import kaggle as kg

    out = out or Path("runs/kaggle") / slug.replace("/", "__") / "output"
    ctx = load_context(site) if do_import else None
    try:
        res = kg.pull(slug, out, ctx.registry if ctx else None, ctx.log if ctx else None)
    except kg.KaggleError as e:
        _kaggle_error(e)
    typer.echo(json.dumps(res, indent=2, default=str))
