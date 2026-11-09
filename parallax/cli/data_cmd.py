"""``parallax data``: build dataset releases, review proposed labels and push releases to Kaggle.

Mounted by the main CLI with ``app.add_typer(data_app, name="data")``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

data_app = typer.Typer(help="Data pipeline: raw footage to a frozen, versioned dataset release.", no_args_is_help=True)

DEFAULT_SITE = "configs/sites/demo.yaml"


def load_context(site: Optional[str]):
    """Load the platform context from a site file, or fall back to defaults when it does not exist."""
    from parallax.core.context import Context

    if site and Path(site).exists():
        return Context.load(site)
    if site and site != DEFAULT_SITE:
        typer.secho(f"site config {site} not found; using default settings", fg=typer.colors.YELLOW, err=True)
    return Context.load(None)


@data_app.command("run")
def run(
    manifest: Path = typer.Option(..., "--manifest", "-m", help="Data source manifest, for example configs/data/demo.yaml"),
    out: Path = typer.Option(Path("data/releases"), "--out", "-o", help="Folder that receives <dataset name>/"),
    stages: Optional[str] = typer.Option(None, "--stages", help="Comma-separated subset of ingest,gate,quality,restore,segment,split,annotate,release"),
    force: bool = typer.Option(False, "--force", help="Re-run stages even when their inputs are unchanged"),
    site: str = typer.Option(DEFAULT_SITE, "--site", help="Site config used for the store and event log"),
) -> None:
    """Run the data pipeline and print the release summary."""
    from parallax.pipelines.data import DataPipelineError, run_data_pipeline

    ctx = load_context(site)
    try:
        result = run_data_pipeline(ctx, manifest, out, stages=stages, force=force)
    except DataPipelineError as e:
        typer.secho(f"data pipeline stopped: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    for name, status in result["stages"].items():
        typer.echo(f"  {name:<9} {status}")
    if "release_id" in result:
        typer.secho(f"release {result['release_id']} written to {result['dir']}", fg=typer.colors.GREEN)
        typer.echo(json.dumps(result["counts"], indent=2))
        typer.echo(f"datasheet: {Path(result['dir']) / 'datasheet.md'}")
    else:
        typer.echo(f"stages written to {result['dir']}")


@data_app.command("review")
def review(
    release: Path = typer.Option(..., "--release", "-r", help="Release folder, for example data/releases/parallax-demo"),
    accept: list[str] = typer.Option([], "--accept", "-a", help="Proposal id to accept (repeatable)"),
    reject: list[str] = typer.Option([], "--reject", "-x", help="Proposal id to reject (repeatable)"),
    reviewer: str = typer.Option("", "--reviewer", help="Name of the person deciding; required with --accept or --reject"),
    note: str = typer.Option("", "--note", help="Optional note stored with the decision"),
    show_all: bool = typer.Option(False, "--all", help="List decided proposals too"),
) -> None:
    """List event labels awaiting a human decision, and accept or reject them by id."""
    from parallax.pipelines.data.annotate import apply_review, load_review

    if not (release / "annotations").exists():
        typer.secho(f"{release} has no annotations; run the annotate stage first", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    if accept or reject:
        try:
            written = apply_review(release, accept=accept, reject=reject, reviewer=reviewer, note=note)
        except ValueError as e:
            typer.secho(str(e), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2)
        for w in written:
            typer.echo(f"{w['proposal_id']}: {w['decision']} by {w['reviewer']}")
        typer.echo("Run 'parallax data run --stages release' to cut a release that includes these decisions.")
        return
    items = load_review(release)
    shown = [p for p in items if show_all or p["status"] == "proposed"]
    if not shown:
        typer.echo("nothing awaiting review")
        return
    for p in shown:
        typer.echo(f"{p['proposal_id']}  [{p['status']}]  {p['kind']:<12} clip {p['clip_id']} frames {p['frame_start']} to {p['frame_end']}")
        typer.echo(f"    reason: {p['reason']}")
    pending = sum(1 for p in items if p["status"] == "proposed")
    typer.echo(f"{pending} proposal(s) awaiting a decision. Use --accept ID or --reject ID with --reviewer NAME.")


@data_app.command("validate-mapping")
def validate_mapping_cmd(
    paths: list[Path] = typer.Argument(None, help="Mapping files; default is every file in configs/data/mappings"),
) -> None:
    """Check dataset mapping files against the label schema in parallax/core/labels.py."""
    from parallax.core.labels import SCHEMA_VERSION, validate_mappings

    files = list(paths or []) or sorted(Path("configs/data/mappings").glob("*.yaml"))
    if not files:
        typer.secho("no mapping files found; pass paths or run from the repository root", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    results = validate_mappings(files)
    for path, error in results.items():
        typer.echo(f"  {'ok  ' if error is None else 'FAIL'} {path}" + (f": {error}" if error else ""))
    failed = sum(1 for e in results.values() if e)
    typer.echo(f"schema {SCHEMA_VERSION}: {len(results) - failed} of {len(results)} mappings valid")
    if failed:
        raise typer.Exit(code=1)


@data_app.command("validate-labels")
def validate_labels_cmd(paths: list[Path] = typer.Argument(..., help="Label files, JSON Lines or a JSON list")) -> None:
    """Check label files against the label schema. Any unknown class or field fails the file."""
    from parallax.core.labels import LabelError, validate_label_file

    failed = 0
    for p in paths:
        try:
            n = validate_label_file(p)
            typer.echo(f"  ok   {p}: {n} labels")
        except (LabelError, OSError, ValueError) as e:
            failed += 1
            typer.echo(f"  FAIL {p}: {e}")
    if failed:
        raise typer.Exit(code=1)


@data_app.command("push-kaggle")
def push_kaggle(
    release: Path = typer.Option(..., "--release", "-r", help="Release folder to upload"),
    slug: str = typer.Option(..., "--slug", help="Kaggle dataset id, username/dataset-name"),
    public: bool = typer.Option(False, "--public", help="Create the dataset public (refused unless every source allows public_release)"),
    message: Optional[str] = typer.Option(None, "--message", help="Version message"),
    licence: str = typer.Option("other", "--licence", help="Kaggle licence name written to dataset-metadata.json"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Upload a release as a new Kaggle dataset, or as a new version of an existing one."""
    from parallax.pipelines.data.kaggle import KaggleError, push_release

    ctx = load_context(site)
    try:
        res = push_release(release, slug, public=public, message=message, licence=licence, ctx=ctx)
    except KaggleError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.secho(f"{res['action']} {res['slug']} ({'public' if res['public'] else 'private'}) for release {res['release_id']}", fg=typer.colors.GREEN)
