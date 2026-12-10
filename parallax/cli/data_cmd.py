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


SITE_INDEX = Path("configs/sites/index.yaml")


def results_sites() -> dict[str, str]:
    """The real sites by id, from ``configs/sites/index.yaml``: the sites whose evaluation runs are results."""
    import yaml

    if not SITE_INDEX.exists():
        return {}
    return {str(k): str(v) for k, v in (yaml.safe_load(SITE_INDEX.read_text(encoding="utf-8")) or {}).items()}


def site_file(site: Optional[str]) -> Optional[str]:
    """A site file path for a path or a site id from the index; None when neither matches."""
    if site and Path(site).exists():
        return site
    path = results_sites().get(site or "")
    return path if path and Path(path).exists() else None


def load_context(site: Optional[str]):
    """Load the platform context from a site file or a site id, or fall back to defaults when neither exists."""
    from parallax.core.context import Context

    path = site_file(site)
    if path:
        return Context.load(path)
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
    edit: list[str] = typer.Option([], "--edit", "-e", help="ID=CLASS: replace the proposed class (repeatable)"),
    reviewer: str = typer.Option("", "--reviewer", help="Name of the person deciding; required with --accept or --reject"),
    note: str = typer.Option("", "--note", help="Optional note stored with the decision"),
    show_all: bool = typer.Option(False, "--all", help="List decided proposals too"),
) -> None:
    """List event labels awaiting a human decision, and accept, edit or reject them by id."""
    from parallax.pipelines.data.annotate import apply_review, load_review

    if not (release / "annotations").exists():
        typer.secho(f"{release} has no annotations; run the annotate stage first", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    if accept or reject or edit:
        try:
            edits = dict(e.split("=", 1) for e in edit if "=" in e)
            if len(edits) != len(edit):
                raise ValueError("--edit takes ID=CLASS, for example --edit prop-1a2b3c=fall")
            written = apply_review(release, accept=accept, reject=reject, edit=edits, reviewer=reviewer, note=note)
        except ValueError as e:
            typer.secho(str(e), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2)
        for w in written:
            label = f" as {w['final_label']}" if w.get("final_label") else ""
            typer.echo(f"{w['proposal_id']}: {w['decision']}{label} by {w['reviewer']}")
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
    typer.echo(f"{pending} proposal(s) awaiting a decision. Use --accept ID, --edit ID=CLASS or --reject ID with --reviewer NAME.")


@data_app.command("index")
def index_cmd(
    root: Path = typer.Argument(..., help="Footage root that holds the camera folders. It is only read."),
    out: Path = typer.Option(..., "--out", "-o", help="Work folder for the index; must be outside the footage root"),
    cameras: Path = typer.Option(Path("configs/sites/campus_cameras.yaml"), "--cameras", help="Camera map with codes and time zone"),
    resolver: Optional[Path] = typer.Option(None, "--resolver", help="Resolver CSV for digit-only names (see resolve-bare-names)"),
    offsets: Path = typer.Option(Path("configs/sites/campus_clock_offsets.yaml"), "--offsets", help="Per-camera clock offsets YAML"),
    site: Optional[str] = typer.Option(None, "--site", help="Site config whose event log records the run"),
) -> None:
    """Build the read-only footage index: one row per video with its start time and where that came from."""
    from parallax.core.footage import FootageWriteRefused
    from parallax.pipelines.data.common import DataPipelineError
    from parallax.pipelines.data.footage_index import build_footage_index, load_clock_offsets

    ctx = load_context(site) if site else None
    try:
        summary = build_footage_index(root, out, cameras=cameras if cameras.exists() else None, resolver=resolver,
                                      clock_offsets=load_clock_offsets(offsets) if offsets.exists() else None, ctx=ctx)
    except (FootageWriteRefused, DataPipelineError) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    c = summary["counts"]
    typer.echo(f"{c['videos']} videos, {summary['hours']:.1f} hours")
    typer.echo(f"  naming styles: {c['naming_style']}")
    typer.echo(f"  start times:   {c['time_status']}  sources: {c['start_time_source']}")
    typer.echo(f"  status:        {c['status']}")
    integ = summary["integrity"]
    if integ["unchanged"]:
        typer.secho(f"integrity: {integ['files_checked']} files checked, footage folder unchanged", fg=typer.colors.GREEN)
    else:
        typer.secho(f"WARNING: the footage folder changed during the run: {integ}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3)
    typer.echo(f"index written to {out}")


@data_app.command("sample")
def sample_cmd(
    index: Path = typer.Option(..., "--index", help="Footage index folder or footage_index.csv"),
    timetable: Path = typer.Option(..., "--timetable", help="Timetable CSV"),
    rooms: Path = typer.Option(..., "--rooms", help="Camera to room CSV; camera ids must equal the index camera codes"),
    out: Path = typer.Option(..., "--out", "-o", help="Plan CSV to write; must be outside the footage root"),
    events: Optional[Path] = typer.Option(None, "--events", help="CSV of machine alarms: camera_code, ts (unix seconds), kind"),
    footage_root: Optional[Path] = typer.Option(None, "--footage-root", help="Footage root, so an output path inside it is refused"),
    seed: int = typer.Option(20261115, "--seed", help="Same seed and inputs always give the same plan"),
    tier_a_sessions: int = typer.Option(6, "--a-sessions", help="Whole classes labelled densely"),
    tier_b_minutes: float = typer.Option(240.0, "--b-minutes", help="Total minutes of sampled windows"),
    timezone: str = typer.Option("Asia/Karachi", "--timezone"),
) -> None:
    """Choose which windows of the two weeks get manual ground truth (tiers A, B and C). Reads only the index."""
    from parallax.core.footage import FootageGuard, FootageWriteRefused
    from parallax.core.timetable import TimetableError, load_timetable
    from parallax.pipelines.data.footage_index import read_index
    from parallax.pipelines.data.sampling import build_plan, read_events, write_plan

    try:
        if footage_root:
            FootageGuard.for_roots([footage_root]).check_output(out)
        tt = load_timetable(timetable, rooms, timezone)
        plan = build_plan(tt, read_index(index), read_events(events) if events else None, seed=seed,
                          a_sessions=tier_a_sessions, b_budget_min=tier_b_minutes)
    except (FootageWriteRefused, TimetableError) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    write_plan(plan, out, timezone)
    typer.echo(f"{len(plan.windows)} windows: A {plan.minutes('A'):.0f} min, B {plan.minutes('B'):.0f} min, C {plan.minutes('C'):.0f} min")
    for n in plan.notes:
        typer.secho(f"note: {n}", fg=typer.colors.YELLOW)
    typer.echo(f"plan written to {out}")


@data_app.command("timetable-import")
def timetable_import_cmd(
    xlsx: Path = typer.Option(..., "--xlsx", help="University timetable workbook"),
    out: Path = typer.Option(..., "--out", "-o", help="Timetable CSV to write"),
    first_room: int = typer.Option(1, "--first-room", help="First undergraduate classroom number to keep"),
    last_room: int = typer.Option(7, "--last-room", help="Last undergraduate classroom number to keep"),
) -> None:
    """Turn the workbook into the platform's timetable CSV, keeping only the classrooms that have cameras."""
    from parallax.pipelines.data.timetable_import import import_workbook, undergraduate_rooms, write_csv

    res = import_workbook(xlsx, undergraduate_rooms(first_room, last_room))
    write_csv(res, out)
    typer.echo(f"{res.sheets} sheets, {res.blocks} section blocks, {len(res.rows)} classes kept in CR{first_room} to CR{last_room}")
    typer.echo(f"{res.unplaced_sessions} advisory sessions have no room and were left out; classes in other rooms were skipped")
    for p in res.problems:
        typer.secho(f"note: {p}", fg=typer.colors.YELLOW)
    typer.echo(f"timetable written to {out}")


@data_app.command("prescreen")
def prescreen_cmd(
    root: Path = typer.Argument(..., help="Footage root. It is only read."),
    index: Path = typer.Option(..., "--index", help="Folder written by parallax data index"),
    out: Path = typer.Option(..., "--out", "-o", help="Work folder for the results; must be outside the footage root"),
    detector: str = typer.Option("motion", "--detector", help="rfdetr on the GPU workstation, motion on a CPU, or none"),
    bucket: float = typer.Option(60.0, "--bucket", help="Seconds per time bucket"),
    detect_every: float = typer.Option(10.0, "--detect-every", help="Seconds between person detector runs"),
    max_videos: Optional[int] = typer.Option(None, "--max-videos", help="Stop after this many new videos; run again to resume"),
    site: Optional[str] = typer.Option(None, "--site", help="Site config whose event log records the run"),
) -> None:
    """Score how busy each video is per minute, from keyframes only. Resumable and read only."""
    from parallax.core.footage import FootageWriteRefused
    from parallax.pipelines.data.common import DataPipelineError
    from parallax.pipelines.data.prescreen import run_prescreen

    try:
        s = run_prescreen(index, root, out, {"detector": detector, "bucket_seconds": bucket, "detect_every_s": detect_every},
                          max_videos=max_videos, ctx=load_context(site) if site else None)
    except (FootageWriteRefused, DataPipelineError) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"screened {s['screened_now']} now, {s['skipped_finished']} already done, {s['remaining']} left; "
               f"{s['videos_screened']} videos in {out}")
    if not s["integrity"]["unchanged"]:
        typer.secho(f"WARNING: the footage folder changed during the run: {s['integrity']}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3)


@data_app.command("resolve-bare-names")
def resolve_bare_names_cmd(
    bare_csv: Path = typer.Argument(..., help="bare_names.csv written by scripts/footage/inspect_bare_names.py"),
    out: Path = typer.Option(..., "--out", "-o", help="Resolver CSV to write"),
    timezone: str = typer.Option("+05:00", "--timezone", help="Site time zone for creation_time tags, which are UTC"),
) -> None:
    """Turn the digit-only name inspection into a resolver file for parallax data index."""
    from parallax.pipelines.data.footage_index import resolve_bare_names

    counts = resolve_bare_names(bare_csv, out, timezone)
    typer.echo(f"resolver written to {out}: {counts}")


@data_app.command("simulate-review")
def simulate_review_cmd(
    release: Path = typer.Option(..., "--release", "-r", help="Release folder whose review queue to answer"),
    truth: Path = typer.Option(..., "--truth", help="Ground truth label file (anomaly records anchored to clip_id)"),
    error_rate: float = typer.Option(0.0, "--error-rate", help="Share of items the simulated annotator gets wrong"),
    seed: int = typer.Option(0, "--seed"),
    reviewer: str = typer.Option("sim-annotator", "--reviewer", help="Pseudonym recorded with each decision"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Measure only; write no decisions"),
    site: Optional[str] = typer.Option(None, "--site", help="Site config whose event log records the run"),
) -> None:
    """Answer the review queue from ground truth, to test the annotation measurements without people.

    The numbers describe the simulator, not annotators, and are never reported as study results.
    """
    from parallax.core.labels import LabelError
    from parallax.pipelines.data.simulate import load_truth, simulate_review

    try:
        truths = load_truth(truth)
        res = simulate_review(release, truths, error_rate, seed, reviewer, write=not dry_run,
                              ctx=load_context(site) if site else None)
    except (LabelError, ValueError, OSError) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    m = res["metrics"]
    if not m.get("items"):
        typer.echo("nothing awaiting review")
        return
    typer.echo(f"{m['items']} items, error rate {error_rate}: gold accuracy {m['gold_accuracy']:.3f}, "
               f"kappa {m['kappa_vs_gold']:.3f}, proposer accuracy {m['proposer_accuracy']:.3f}")
    typer.echo(f"  actions: {m['actions']}  accepted when wrong: {m['accepted_when_wrong']}")
    typer.echo("Simulated numbers test the measurement code; they are not annotation results.")


@data_app.command("queue")
def queue_cmd(
    tasks: str = typer.Option(..., "--tasks", help="Comma separated label task names"),
    size: int = typer.Option(100, "--size", help="Items in the queue, hidden gold included"),
    seed: int = typer.Option(0, "--seed"),
    name: str = typer.Option("queue", "--name"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Build the review queue: 40 percent uncertain, 30 percent diverse, 20 percent disagreement, 10 percent random, 5 percent hidden gold."""
    from parallax.cli.annotate_cmd import _spec
    from parallax.pipelines.annotation.queue import QueueError, build_queue

    try:
        q = build_queue(load_context(site), [_spec(t.strip()) for t in tasks.split(",") if t.strip()], size, seed, name)
    except QueueError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"queue {q['queue_id']}: {len(q['item_ids'])} items {q['counts']}")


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
    expanded: list[Path] = []
    for p in paths:
        # A folder means every label file below it, such as the output of parallax annotate auto.
        expanded += sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    for p in expanded:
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
