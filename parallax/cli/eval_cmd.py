"""``parallax eval``: one command runs every evaluation suite; the gate promotes bundles on evidence.

Mounted by the main CLI with ``app.add_typer(eval_app, name="eval")``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from parallax.cli.data_cmd import DEFAULT_SITE, load_context, results_sites, site_file

eval_app = typer.Typer(help="Evaluation: run suites, gate releases, read reports.", no_args_is_help=True)


def _parse_overrides(values: list[str]) -> dict[str, str]:
    out = {}
    for v in values:
        key, sep, target = v.partition("=")
        if not sep or "/" not in key:
            raise typer.BadParameter(f"--bundle expects module/component=path_or_version, got {v!r}")
        out[key] = target
    return out


@eval_app.command("run")
def run(
    suite: list[str] = typer.Option([], "--suite", "-s", help="Suite name or file stem (repeatable)"),
    module: Optional[str] = typer.Option(None, "--module", help="Only suites of this module"),
    tag: list[str] = typer.Option([], "--tag", help="Only suites with this tag (repeatable)"),
    run_all: bool = typer.Option(False, "--all", help="Run every suite (the default when no filter is given)"),
    bundle: list[str] = typer.Option([], "--bundle", help="Override a bundle: module/component=path_or_version"),
    suites_dir: Optional[Path] = typer.Option(None, "--suites-dir", help="Folder of suite YAML files"),
    trigger: str = typer.Option("manual", "--trigger", help="Who started the run: manual, schedule, ci"),
    strict: bool = typer.Option(False, "--strict", help="Exit with code 1 when any suite fails, errors or regresses"),
    site: str = typer.Option(DEFAULT_SITE, "--site", help="Site file, or a site id from configs/sites/index.yaml"),
    write_results: bool = typer.Option(True, "--results/--no-results", help="On a site of configs/sites/index.yaml, write results/eval_<site>.json and its README row"),
    pushgateway: Optional[str] = typer.Option(None, "--pushgateway", help="Push this run's numbers to a Prometheus Pushgateway at this base URL, for the Model quality Grafana dashboard"),
) -> None:
    """Run evaluation suites and write runs/eval/<run_id>/report.md and report.json.

    On a real site named in ``configs/sites/index.yaml`` the run is also written to ``results/``
    (task A1), so ``parallax eval run --site meva_a --all`` is the one command per site.
    """
    from parallax.pipelines.evaluation import filter_suites, load_suites, run_suites

    ctx = load_context(site)
    suites = load_suites(suites_dir)
    if not run_all and (suite or module or tag):
        suites = filter_suites(suites, names=suite, module=module, tags=tag)
    site_id = ctx.settings.site
    indexed = results_sites().get(site_id)
    for_results = bool(write_results and indexed and site_file(site) and Path(site_file(site)).resolve() == Path(indexed).resolve())
    left_out: list[str] = []
    if for_results:
        # A run that becomes a site's results never scores synthetic footage or the demo, whose
        # numbers are not results (CLAUDE.md rule 6), and does not spend hours rendering them.
        from parallax.pipelines.evaluation.results import NOT_RESULT_TAGS

        left_out = [s["name"] for s in suites if NOT_RESULT_TAGS & set(s.get("tags") or [])]
        suites = [s for s in suites if s["name"] not in left_out]
        if left_out:
            typer.echo(f"left out, synthetic or demo footage: {', '.join(left_out)}")
    if not suites:
        typer.secho("no suites matched", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(code=2)
    result = run_suites(ctx, suites, bundle_overrides=_parse_overrides(bundle), trigger=trigger)
    for r in result["results"]:
        colour = {"pass": typer.colors.GREEN, "fail": typer.colors.RED, "error": typer.colors.RED}.get(r["status"], typer.colors.YELLOW)
        extra = r.get("reason") or ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r["metrics"].items())
        typer.secho(f"{r['status']:<8} {r['suite']:<28} {extra}", fg=colour)
        for g in r.get("regressions", []):
            typer.secho(f"         regression on {g['metric']}: {g['baseline']} to {g['value']}", fg=typer.colors.RED)
    s = result["summary"]
    typer.echo(f"run {result['run_id']}: {s['status']} ({s['pass']} pass, {s['fail']} fail, {s['skipped']} skipped, {s['error']} error, {s['regressions']} regressions)")
    typer.echo(f"report: {Path(result['report_dir']) / 'report.md'}")
    if pushgateway:
        from parallax.pipelines.evaluation.pushgateway import push_run

        try:
            push_run(result, site_id, pushgateway)
            typer.echo(f"pushed to {pushgateway} (job=parallax_eval, site={site_id})")
        except RuntimeError as e:
            typer.secho(f"pushgateway push failed: {e}", fg=typer.colors.RED, err=True)
    if for_results:
        from parallax.pipelines.evaluation.results import write_site_results

        out = write_site_results(site_id, result, left_out=left_out)
        typer.echo(f"results: {out} and results/README.md")
        if run_all or not (suite or module or tag):
            _refresh_tables(site_id, result["run_id"])
    if strict and s["status"] == "fail":
        raise typer.Exit(code=1)


def _refresh_tables(site_id: str, run_id: str) -> None:
    """Produce the site's results tables again under ``run_id`` and say what happened to each."""
    from parallax.pipelines.evaluation.results import code_commit
    from parallax.pipelines.evaluation.tables import refresh_tables

    for o in refresh_tables(site_id, run_id, code_commit()):
        colour = {"written": typer.colors.GREEN, "recorded": None}.get(o["status"], typer.colors.YELLOW)
        typer.secho(f"{o['status']:<8} {o['file']:<36} {o['detail']}", fg=colour)


@eval_app.command("tables")
def tables(site: str = typer.Option(..., "--site", help="Site id from configs/sites/index.yaml")) -> None:
    """Write every results table of a site with its run id, without scoring the suites again.

    ``parallax eval run --site <id> --all`` does this too, after the suites, and then the
    tables share the id of that evaluation run. Run alone, this command makes an id of its own, marked
    ``tables``, so nobody reads it as a run of the suites.
    """
    import uuid
    from datetime import datetime, timezone

    if site not in results_sites():
        raise typer.BadParameter(f"{site} is not a site of configs/sites/index.yaml, and only those have results")
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-tables-{uuid.uuid4().hex[:6]}"
    typer.echo(f"run {run_id}")
    _refresh_tables(site, run_id)


@eval_app.command("gate")
def gate(
    module: str = typer.Argument(...),
    component: str = typer.Argument(...),
    version: str = typer.Argument(...),
    suites_dir: Optional[Path] = typer.Option(None, "--suites-dir"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Run the gate suites for a staged bundle and promote or reject it."""
    from parallax.pipelines.evaluation import run_gate

    ctx = load_context(site)
    d = run_gate(ctx, module, component, version, suites_dir=suites_dir)
    colour = typer.colors.GREEN if d["promoted"] else (typer.colors.RED if d["status"] == "rejected" else typer.colors.YELLOW)
    typer.secho(f"{d['key']} {d['version']}: {d['status']}", fg=colour)
    for r in d.get("reasons", []):
        typer.echo(f"  {r}")
    if not d["promoted"]:
        raise typer.Exit(code=1)


@eval_app.command("list")
def list_suites(
    suites_dir: Optional[Path] = typer.Option(None, "--suites-dir"),
) -> None:
    """List every registered suite."""
    from parallax.pipelines.evaluation import load_suites

    for s in load_suites(suites_dir):
        comp = f"{s['module']}/{s['component'] or '-'}"
        marks = ", ".join(f"{k} {v}" for k, v in s["pass_marks"].items()) or "no pass marks"
        typer.echo(f"{s['name']:<28} {comp:<26} {'gate' if s['gate'] else '    '}  {marks}")


@eval_app.command("report")
def report(
    run_id: str = typer.Argument(..., help="Run id, or 'latest'"),
    as_json: bool = typer.Option(False, "--json", help="Print report.json instead of report.md"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Print the report of a recorded run."""
    from parallax.pipelines.evaluation.runner import report_markdown, runs_root

    ctx = load_context(site)
    if run_id == "latest":
        runs = ctx.store.query("eval_run", limit=1)
        if not runs:
            typer.secho("no evaluation runs recorded", fg=typer.colors.YELLOW, err=True)
            raise typer.Exit(code=2)
        run_id = runs[0]["run_id"]
    folder = runs_root(ctx) / run_id
    path = folder / ("report.json" if as_json else "report.md")
    if path.exists():
        typer.echo(path.read_text())
        return
    doc = ctx.store.get("eval_run", run_id)
    if doc is None:
        typer.secho(f"no run {run_id} in {runs_root(ctx)} or the store", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(json.dumps(doc, indent=2) if as_json else report_markdown(doc))
