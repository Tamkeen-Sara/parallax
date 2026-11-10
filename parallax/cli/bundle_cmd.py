"""``parallax bundle ...``: validate, import, list, wrap and promote model bundles.

Mounted by the main CLI with ``app.add_typer(bundle_app, name="bundle")``.
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import typer

bundle_app = typer.Typer(help="Validate, import, list, wrap and promote model bundles.", no_args_is_help=True)

DEFAULT_SITE = "configs/sites/demo.yaml"
SiteOption = typer.Option(DEFAULT_SITE, "--site", help="Site config that says where the registry, store and event log live.")


def load_context(site: Optional[str] = DEFAULT_SITE):
    """Load the platform context for a site, falling back to default settings when the file is missing."""
    from parallax.core.config import Settings
    from parallax.core.context import Context

    if site and Path(site).exists():
        return Context.load(site)
    if site and site != DEFAULT_SITE:
        raise typer.BadParameter(f"site config not found: {site}")
    typer.echo(f"note: {DEFAULT_SITE} not found, using default settings (registry in ./artifacts)", err=True)
    return Context.from_settings(Settings())


def _with_bundle_dir(path: Path):
    """Yield a folder for a bundle given as a folder or a zip (extracted to a temporary folder)."""

    class _Ctx:
        def __enter__(self):
            if path.is_dir():
                self.tmp = None
                return path
            if path.is_file() and path.suffix == ".zip":
                self.tmp = tempfile.TemporaryDirectory()
                with zipfile.ZipFile(path) as zf:
                    zf.extractall(self.tmp.name)
                found = sorted(Path(self.tmp.name).rglob("manifest.json"))
                return found[0].parent if found else Path(self.tmp.name)
            raise typer.BadParameter(f"not a bundle folder or .zip: {path}")

        def __exit__(self, *exc):
            if self.tmp is not None:
                self.tmp.cleanup()

    return _Ctx()


def check_bundle(path: Path) -> tuple[list[str], list[str], dict]:
    """Return (errors, contract warnings, manifest) for a bundle folder or zip."""
    from parallax.core.bundle import load_manifest, validate_bundle
    from parallax.pipelines.training.wrap import contract_warnings

    with _with_bundle_dir(path) as d:
        errors = validate_bundle(d)
        manifest: dict = {}
        warns: list[str] = []
        if not errors or (d / "manifest.json").exists():
            try:
                manifest = load_manifest(d)
                cal = json.loads((d / "calibration.json").read_text()) if (d / "calibration.json").exists() else {}
                warns = contract_warnings(manifest.get("module", ""), manifest.get("component", ""), manifest.get("io", {}), manifest.get("preprocess", {}), cal)
            except Exception:
                pass
    return errors, warns, manifest


@bundle_app.command("validate")
def validate_cmd(path: Path = typer.Argument(..., help="Bundle folder or .zip")) -> None:
    """Check a bundle against the contract without importing it."""
    errors, warns, m = check_bundle(path)
    for w in warns:
        typer.echo(f"warning: {w}")
    if errors:
        for e in errors:
            typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"valid: {m.get('module')}/{m.get('component')} {m.get('name')} version {m.get('version')} ({m.get('framework')})")


def _try_gate(ctx, module: str, component: str, version: str):
    """Run the evaluation gate if that package exists. Returns its result, or None if it is missing."""
    try:
        from parallax.pipelines.evaluation.gate import run_gate
    except ImportError:
        return None
    return run_gate(ctx, module, component, version)


def _report_gate(gate) -> None:
    """Print the gate decision. Exit with code 3 when the gate ran but did not promote, so scripts can tell."""
    typer.echo(json.dumps(gate, indent=2, default=str) if isinstance(gate, dict) else str(gate))
    if isinstance(gate, dict) and gate.get("promoted") is False:
        typer.echo(f"not promoted: gate status '{gate.get('status')}'; the version stays staged unless the gate rejected it", err=True)
        raise typer.Exit(code=3)


@bundle_app.command("import")
def import_cmd(
    path: Path = typer.Argument(..., help="Bundle folder or .zip"),
    promote: bool = typer.Option(False, "--promote", help="Run the evaluation gate after import; the gate decides promotion"),
    note: str = typer.Option("", "--note", help="Free text stored with the registry entry"),
    site: str = SiteOption,
) -> None:
    """Validate a bundle and stage it in the registry."""
    from parallax.core.bundle import BundleError

    ctx = load_context(site)
    try:
        res = ctx.registry.import_bundle(path, note=note)
    except BundleError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    module, component = res["key"].split("/")
    tag = ctx.registry.licence_tag(module, component, res["version"])
    ctx.log.append("bundle_imported", actor="operator", payload={"source": str(path), "licence_tag": tag, **res})
    typer.echo(f"staged {res['key']} version {res['version']} ({tag} licence) at {res['path']}")
    if promote:
        gate = _try_gate(ctx, module, component, res["version"])
        if gate is None:
            typer.echo(
                "refusing to promote: the evaluation gate (parallax.pipelines.evaluation.gate) is not installed. "
                f"The bundle stays staged. Override by hand with: parallax bundle promote {module} {component} {res['version']} --force",
                err=True,
            )
            raise typer.Exit(code=2)
        _report_gate(gate)


@bundle_app.command("tag")
def tag_cmd(
    module: str = typer.Argument(...),
    component: str = typer.Argument(...),
    version: str = typer.Argument(...),
    tag: str = typer.Option(..., "--tag", help="product or research"),
    reason: str = typer.Option(..., "--reason", help="Why, for example which licences you checked"),
    site: str = SiteOption,
) -> None:
    """Set the licence tag of a version imported before tags existed. The change is logged."""
    from parallax.core.bundle import BundleError

    ctx = load_context(site)
    try:
        ctx.registry.set_licence_tag(module, component, version, tag)
    except BundleError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    ctx.log.append("bundle_tagged", actor="operator", payload={"module": module, "component": component, "version": version,
                                                                "tag": tag, "reason": reason})
    typer.echo(f"{module}/{component} {version} is now tagged {tag}")


@bundle_app.command("list")
def list_cmd(site: str = SiteOption, as_json: bool = typer.Option(False, "--json", help="Print the raw registry entries")) -> None:
    """List registry entries and their versions."""
    ctx = load_context(site)
    entries = ctx.registry.list()
    if as_json:
        typer.echo(json.dumps(entries, indent=2))
        return
    if not entries:
        typer.echo("registry is empty")
        return
    for key, entry in sorted(entries.items()):
        typer.echo(f"{key}  production: {entry.get('production') or 'none'}")
        for ver, v in sorted(entry["versions"].items()):
            headline = ""
            for ds, m in (v.get("metrics") or {}).items():
                if isinstance(m, dict) and "rank1" in m:
                    headline = f"  {ds} rank1 {m['rank1']:.3f} mAP {m.get('mAP', 0):.3f}"
                    break
            typer.echo(f"  {ver}  {v['status']:<10} {v['name']}{headline}")


@bundle_app.command("wrap")
def wrap_cmd(
    spec: Path = typer.Argument(..., help="YAML spec describing the loose files"),
    out: Path = typer.Option(..., "--out", help="Output bundle folder; a .zip is written next to it"),
    no_zip: bool = typer.Option(False, "--no-zip", help="Write only the folder"),
) -> None:
    """Turn loose model files plus a small YAML spec into a valid bundle."""
    from parallax.core.bundle import BundleError
    from parallax.pipelines.training.wrap import wrap

    try:
        path, warns = wrap(spec, out, make_zip=not no_zip)
    except (BundleError, FileNotFoundError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    for w in warns:
        typer.echo(f"warning: {w}")
    typer.echo(f"wrote {path}")


@bundle_app.command("promote")
def promote_cmd(
    module: str = typer.Argument(...),
    component: str = typer.Argument(...),
    version: str = typer.Argument(...),
    force: bool = typer.Option(False, "--force", help="Promote without the gate (manual override, logged with actor 'operator')"),
    note: str = typer.Option("", "--note", help="Why the override was needed; stored in the event log"),
    site: str = SiteOption,
) -> None:
    """Make a staged version the production version."""
    from parallax.core.bundle import BundleError

    ctx = load_context(site)
    entry = ctx.registry.list().get(f"{module}/{component}")
    if not entry or version not in entry["versions"]:
        typer.echo(f"error: {module}/{component} has no version {version}; see parallax bundle list", err=True)
        raise typer.Exit(code=1)
    if not force:
        gate = _try_gate(ctx, module, component, version)
        if gate is None:
            typer.echo("refusing to promote: the evaluation gate is not installed. Use --force for a logged manual override.", err=True)
            raise typer.Exit(code=2)
        _report_gate(gate)
        return
    previous = entry.get("production")
    try:
        ctx.registry.promote(module, component, version, gate={"forced": True, "actor": "operator", "note": note})
    except BundleError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    ctx.log.append(
        "bundle_promoted",
        actor="operator",
        payload={"key": f"{module}/{component}", "version": version, "previous": previous, "forced": True, "note": note},
    )
    typer.echo(f"promoted {module}/{component} {version} to production (forced; previous: {previous or 'none'})")
