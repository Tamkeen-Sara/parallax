"""``parallax annotate``: the annotation engine from the command line.

Typical flow on public data:

    parallax annotate records --from-store pairs --site configs/sites/chirla.yaml --out runs/ann/pairs
    parallax annotate run --task identity_pair --records runs/ann/pairs/records.jsonl --site ...
    parallax annotate simulate --task identity_pair --gold runs/ann/pairs/gold.json --error-rate 0.1 --site ...
    parallax annotate measure --task identity_pair --gold runs/ann/pairs/gold.json --site ...
    parallax annotate release --tasks identity_pair --out runs/ann/releases --site ...

Model proposers on public data run on Kaggle: ``export-batch``, then ``kaggle-run``, then ``run``
with ``--answers``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

annotate_app = typer.Typer(help="Annotation engine: Event Records, proposers, judges, review, measurement, releases.",
                           no_args_is_help=True)

DEFAULT_SITE = "configs/sites/demo.yaml"
TASKS = Path("configs/annotation/tasks")


def _ctx(site: str):
    from parallax.cli.data_cmd import load_context

    return load_context(site)


def _spec(task: str):
    from parallax.pipelines.annotation.spec import SpecError, load_spec

    path = TASKS / f"{task}.yaml"
    if not path.exists():
        typer.secho(f"no task spec {path}; see parallax annotate tasks", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    try:
        return load_spec(path)
    except SpecError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)


def _gold(path: Optional[Path]) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8")) if path else {}


@annotate_app.command("tasks")
def tasks_cmd() -> None:
    """List and validate every label task spec."""
    from parallax.pipelines.annotation.spec import SpecError, load_spec

    bad = 0
    for p in sorted(TASKS.glob("*.yaml")):
        try:
            s = load_spec(p)
            typer.echo(f"  ok   {s.name:<26} {s.module:<8} {s.unit:<14} proposer {s.proposer.backend}:{s.proposer.rule or s.proposer.model}"
                       f"  routing {s.routing}")
        except SpecError as e:
            bad += 1
            typer.echo(f"  FAIL {p.name}: {e}")
    if bad:
        raise typer.Exit(code=1)


@annotate_app.command("records")
def records_cmd(
    out: Path = typer.Option(..., "--out", "-o", help="Folder for records.jsonl and, where known, gold.json"),
    release: Optional[Path] = typer.Option(None, "--release", help="Data pipeline release folder: one record per clip"),
    from_store: Optional[str] = typer.Option(None, "--from-store", help="pairs or tracklets, from the site's store"),
    max_pairs: int = typer.Option(500, "--max-pairs"),
    seed: int = typer.Option(0, "--seed"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Build Event Records from a data release or from the live store."""
    from parallax.pipelines.annotation import records as R
    from parallax.pipelines.data.common import write_jsonl

    gold: dict[str, str] = {}
    if release:
        recs = R.clip_records_from_release(release)
    elif from_store == "pairs":
        recs, gold = R.pair_records_from_store(_ctx(site), max_pairs=max_pairs, seed=seed)
    elif from_store == "tracklets":
        recs = R.tracklet_records_from_store(_ctx(site))
    else:
        typer.secho("pass --release or --from-store pairs|tracklets", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    write_jsonl(out / "records.jsonl", recs)
    if gold:
        (out / "gold.json").write_text(json.dumps(gold, indent=1, sort_keys=True), encoding="utf-8")
    classes = sorted({r["data_class"] for r in recs})
    typer.echo(f"{len(recs)} records ({', '.join(classes)}), {len(gold)} with gold labels, written to {out}")


@annotate_app.command("run")
def run_cmd(
    task: str = typer.Option(..., "--task", "-t"),
    records: Path = typer.Option(..., "--records", "-r"),
    answers: Optional[Path] = typer.Option(None, "--answers", help="answers.jsonl from a Kaggle batch, for model steps"),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Lab model server for openai_compatible steps"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Propose, judge and route every record for one task."""
    from parallax.pipelines.annotation.backends import BackendError, RecordedBackend, make_backend
    from parallax.pipelines.annotation.engine import load_records, run_task

    spec = _spec(task)
    ctx = _ctx(site)
    rec = RecordedBackend.from_jsonl(answers) if answers else None
    try:
        backends = {"proposer": rec if (rec and spec.proposer.backend != "rule") else make_backend(spec.proposer, rec, base_url, tuple(ctx.settings.agent.lab_hosts))}
        if spec.judge:
            backends["judge"] = rec if rec else make_backend(spec.judge, rec, base_url, tuple(ctx.settings.agent.lab_hosts))
        res = run_task(ctx, spec, load_records(records), backends)
    except BackendError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(json.dumps(res["counts"]))


@annotate_app.command("simulate")
def simulate_cmd(
    task: str = typer.Option(..., "--task", "-t"),
    gold: Path = typer.Option(..., "--gold"),
    error_rate: float = typer.Option(0.1, "--error-rate"),
    seed: int = typer.Option(0, "--seed"),
    annotator: str = typer.Option("sim-annotator", "--annotator"),
    condition: str = typer.Option("B", "--condition"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Answer awaiting items from gold labels with the simulated annotator. Never study results."""
    from parallax.pipelines.annotation.study import simulate_task_review

    counts = simulate_task_review(_ctx(site), _spec(task), _gold(gold), error_rate, seed, annotator, condition)
    typer.echo(f"{counts}  (simulated; tests the measurement path only)")


@annotate_app.command("measure")
def measure_cmd(
    task: str = typer.Option(..., "--task", "-t"),
    gold: Path = typer.Option(..., "--gold"),
    out: Optional[Path] = typer.Option(None, "--out", help="JSON file; the task's entry is added or replaced"),
    dataset: str = typer.Option("", "--dataset", help="Dataset name written beside the numbers"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Per task proposer and judge accuracy, false accept rate, action rates, kappa and error taxonomy."""
    from parallax.pipelines.annotation.study import measure_task

    m = measure_task(_ctx(site), _spec(task), _gold(gold))
    m["dataset"] = dataset
    typer.echo(json.dumps(m, indent=1, default=str))
    if out:
        data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"tasks": {}}
        data.setdefault("tasks", {})[task] = m
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=1, sort_keys=True, default=str), encoding="utf-8")


@annotate_app.command("gold")
def gold_cmd(
    task: str = typer.Option(..., "--task", "-t"),
    gold: Path = typer.Option(..., "--gold", help="Record id to label, from public ground truth or adjudication"),
    fraction: float = typer.Option(0.1, "--fraction", help="Share of the task's items with gold to hold as hidden gold"),
    seed: int = typer.Option(0, "--seed"),
    source: str = typer.Option("public ground truth", "--source"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Hold back a sample of items with known labels as hidden gold for the review queue."""
    import random

    from parallax.pipelines.annotation.queue import register_gold
    from parallax.pipelines.annotation.study import items_of

    ctx = _ctx(site)
    g = _gold(gold)
    items = sorted((it for it in items_of(ctx, task, "awaiting_review") if it["record_id"] in g), key=lambda r: r["item_id"])
    picked = random.Random(seed).sample(items, round(len(items) * fraction))
    for it in picked:
        register_gold(ctx, it["item_id"], g[it["record_id"]], source)
    typer.echo(f"{len(picked)} of {len(items)} items held as hidden gold for {task}")


@annotate_app.command("study")
def study_cmd(
    queue_id: str = typer.Option(..., "--queue", help="Queue id from parallax data queue"),
    annotators: str = typer.Option(..., "--annotators", help="Comma separated pseudonyms, such as ann01,ann02,ann03"),
    seed: int = typer.Option(0, "--seed"),
    double_fraction: float = typer.Option(0.2, "--double-fraction", help="Share of items given to a second annotator"),
    name: str = typer.Option("study", "--name"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Create an annotation study: assignment, Latin square conditions and double annotation, from a fixed seed."""
    from parallax.pipelines.annotation.review_service import StudyError, create_study

    try:
        s = create_study(_ctx(site), queue_id, [a.strip() for a in annotators.split(",") if a.strip()], seed, double_fraction, name)
    except StudyError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"study {s['study_id']}: {', '.join(f'{a} {len(v)} items' for a, v in s['assignment'].items())}, "
               f"{s['double_items']} doubly annotated")


@annotate_app.command("add-user")
def add_user_cmd(
    pseudonym: str = typer.Option(..., "--pseudonym", help="One word such as ann03; never a real name"),
    roles: str = typer.Option("annotator", "--roles", help="Comma separated: viewer, operator, annotator, adjudicator, site_admin, admin"),
    password_env: str = typer.Option("PARALLAX_NEW_PASSWORD", "--password-env", help="Environment variable holding the password"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Create a local account. The password is read from an environment variable, never from the command line."""
    import os

    from parallax.api.auth import AuthError, create_user

    password = os.environ.get(password_env, "")
    try:
        u = create_user(_ctx(site), pseudonym, password, [r.strip() for r in roles.split(",") if r.strip()])
    except AuthError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"account {u['pseudonym']} with roles {u['roles']}")


@annotate_app.command("judge-eval")
def judge_eval_cmd(
    task: str = typer.Option(..., "--task", "-t"),
    dataset: str = typer.Option(..., "--dataset", help="Public dataset the gold labels come from"),
    gold: Path = typer.Option(..., "--gold"),
    out: Optional[Path] = typer.Option(None, "--out", help="JSON file; the task's judge table is added or replaced"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Measure a task's judge on public data: agreement, false accept rate, and by confidence band.

    Exits with code 1 when the spec asks for auto accept but the judge fails its threshold, so the
    task stays with people.
    """
    from parallax.pipelines.annotation.judge_eval import JudgeEvalError, evaluate_judge

    spec = _spec(task)
    try:
        r = evaluate_judge(_ctx(site), spec, _gold(gold), dataset)
    except JudgeEvalError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    typer.echo(f"{task} on {dataset}, judges {r['judges']}: {r['items']} items")
    typer.echo(f"  {'band':<12} {'items':>6} {'agreement':>10} {'false accept':>13} {'false reject':>13} {'unsure':>7}")
    for b in [{"confidence": "all", **r}] + r["by_confidence"]:
        typer.echo(f"  {b['confidence']:<12} {b['items']:>6} {fmt(b['agreement']):>10} {fmt(b['false_accept_rate']):>13} "
                   f"{fmt(b['false_reject_rate']):>13} {fmt(b['unsure_rate']):>7}")
    typer.echo(f"  {r['reason']}")
    if out:
        data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"tasks": {}}
        data.setdefault("judges", {})[task] = {k: v for k, v in r.items() if k != "measured_at"}
        out.write_text(json.dumps(data, indent=1, sort_keys=True, default=str), encoding="utf-8")
    if spec.routing == "auto_accept" and not r["auto_accept_allowed"]:
        typer.secho("auto accept refused for this task; every item goes to a person", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(code=1)


@annotate_app.command("release")
def release_cmd(
    tasks: str = typer.Option(..., "--tasks", help="Comma separated task names"),
    out: Path = typer.Option(Path("runs/annotation/releases"), "--out"),
    name: str = typer.Option("labels", "--name"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Freeze the decided labels of the chosen tasks into a hashed release with module exports."""
    from parallax.pipelines.annotation.release import ReleaseError, build_label_release

    try:
        rel = build_label_release(_ctx(site), [_spec(t.strip()) for t in tasks.split(",") if t.strip()], out, name)
    except ReleaseError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"release {rel['release_id']}: {rel['labels']} labels in {rel['dir']}, routes {rel['routes']}")


@annotate_app.command("refine")
def refine_cmd(
    task: str = typer.Option(..., "--task", "-t"),
    out: Path = typer.Option(..., "--out", help="File of proposed changes for a person to approve"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Classify reviewer corrections and write proposed prompt or structure changes. Nothing is applied."""
    from parallax.pipelines.annotation.refine import propose_changes

    rows = propose_changes(_ctx(site), _spec(task), out)
    for r in rows:
        typer.echo(f"  {r['count']:>4}  {r['category']:<20} {r['stage']:<12} {r['kind']:<18} {r['suggestion']}")
    typer.echo(f"{len(rows)} proposals written to {out}; a person must approve them before anything changes")


@annotate_app.command("adapt")
def adapt_cmd(
    task: str = typer.Option(..., "--task", "-t"),
    records: Path = typer.Option(..., "--records", "-r"),
    gold: Path = typer.Option(..., "--gold"),
    out: Path = typer.Option(Path("runs/annotation/adapt"), "--out"),
) -> None:
    """Backward inference from 10 to 20 examples: which record fields the task needs, and a draft prompt."""
    from parallax.pipelines.annotation.adapt import draft_adaptation
    from parallax.pipelines.annotation.engine import load_records

    res = draft_adaptation(_spec(task), load_records(records), _gold(gold), out)
    typer.echo(f"suggested requires: {res['requires']}  (draft in {out}; review before copying into the spec)")


@annotate_app.command("export-batch")
def export_batch_cmd(
    tasks: str = typer.Option(..., "--tasks"),
    records: Path = typer.Option(..., "--records", "-r"),
    out: Path = typer.Option(..., "--out"),
) -> None:
    """Write a batch folder of public records for model steps on Kaggle. Campus records are refused."""
    from parallax.pipelines.annotation.backends import CampusDataRefused
    from parallax.pipelines.annotation.engine import load_records
    from parallax.pipelines.annotation.kaggle_batch import export_batch

    try:
        res = export_batch([_spec(t.strip()) for t in tasks.split(",")], load_records(records), out)
    except CampusDataRefused as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"batch of {res['records']} public records for {res['tasks']} written to {res['dir']}")


@annotate_app.command("kaggle-run")
def kaggle_run_cmd(
    batch: Path = typer.Option(..., "--batch"),
    batch_slug: str = typer.Option(..., "--batch-slug", help="owner/name of the private batch dataset"),
    code_slug: str = typer.Option("tamkeensara/parallax-code", "--code-slug"),
    kernel_slug: str = typer.Option("tamkeensara/parallax-annotate", "--kernel-slug"),
    out: Path = typer.Option(Path("runs/annotation/kaggle"), "--out"),
) -> None:
    """Run a public batch on a Kaggle GPU and download answers.jsonl."""
    from parallax.pipelines.annotation.kaggle_batch import run_remote

    res = run_remote(batch, batch_slug, code_slug, kernel_slug, out)
    typer.echo(json.dumps(res))


@annotate_app.command("auto")
def auto_cmd(
    site: str = typer.Option(DEFAULT_SITE, "--site", help="Site file whose cameras name the videos"),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder: labels/, event_records.jsonl, manifest.json and work/"),
    start_s: float = typer.Option(0.0, "--start-s", help="Start of the window in each video, in seconds"),
    end_s: Optional[float] = typer.Option(None, "--end-s", help="End of the window in each video, in seconds"),
    max_videos: Optional[int] = typer.Option(None, "--max-videos"),
    max_frames: Optional[int] = typer.Option(None, "--max-frames", help="Stop after this many sampled frames in total"),
    chunk_s: float = typer.Option(60.0, "--chunk-s", help="Length of one clip Event Record in seconds"),
    max_pairs: int = typer.Option(300, "--max-pairs", help="Most identity pairs to propose"),
    sample_fps: Optional[float] = typer.Option(None, "--sample-fps"),
    index: Optional[Path] = typer.Option(None, "--index", help="Footage index folder from parallax data index, instead of the site's cameras"),
    footage_root: Optional[Path] = typer.Option(None, "--footage-root", help="Footage folder the index was built from (read only)"),
    clips: Optional[Path] = typer.Option(None, "--clips", help="JSON Lines of video_id, start_s, end_s to limit an index run"),
    vlm_base_url: Optional[str] = typer.Option(None, "--vlm-base-url", help="Vision language model server on the lab network"),
    vlm_model: Optional[str] = typer.Option(None, "--vlm-model"),
    vlm_tasks: Optional[str] = typer.Option(None, "--vlm-tasks", help="Comma separated vision tasks to run, for example search_description. Default runs all three. Fewer tasks finish much sooner on a CPU"),
    seed: int = typer.Option(0, "--seed"),
) -> None:
    """Video in, every label of docs/LABELS.md out, with no person in the loop. Writes a manifest of what ran and what was skipped."""
    from parallax.core.footage import FootageWriteRefused
    from parallax.orchestrator.llm import EgressRefused
    from parallax.pipelines.annotation.auto import AutoError, AutoOptions, run_auto

    opts = AutoOptions(site=site, out=out, start_s=start_s, end_s=end_s, max_videos=max_videos, max_frames=max_frames, chunk_s=chunk_s,
                       max_pairs=max_pairs, seed=seed, sample_fps=sample_fps, index=index, footage_root=footage_root, clips=clips,
                       vlm_base_url=vlm_base_url, vlm_model=vlm_model,
                       vlm_tasks=tuple(x.strip() for x in vlm_tasks.split(",") if x.strip()) if vlm_tasks else None)
    try:
        m = run_auto(opts)
    except (AutoError, EgressRefused, FootageWriteRefused) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"{m['frames_processed']} frames, {len(m['videos'])} videos, data_class {m['data_class']}")
    for k, v in sorted(m["counts"].items()):
        typer.echo(f"  {k:<18} {v}")
    typer.echo(f"{len(m['skipped'])} items skipped, each with its reason, in {out / 'manifest.json'}")


@annotate_app.command("render-video")
def render_video_cmd(
    camera: str = typer.Option(..., "--camera", help="Camera id from the site file"),
    start_s: float = typer.Option(0.0, "--start-s", help="Seconds into the recording"),
    end_s: float = typer.Option(600.0, "--end-s"),
    out: Path = typer.Option(..., "--out", help="Where to write the .webm. Must be outside the footage folder"),
    run: Path = typer.Option(None, "--run", help="annotate auto output folder; its description labels are drawn under each person"),
    site: str = typer.Option(DEFAULT_SITE, "--site", help="Site file whose store holds the run's tracklets"),
) -> None:
    """Render the footage with a box, an id and a description for every person in view, read from the run's store."""
    import shutil

    from parallax.core.footage import FootageGuard
    from parallax.live.clips import make_clip

    ctx = _ctx(site)
    out = Path(out)
    FootageGuard.for_roots([Path(c.source).parent for c in ctx.settings.cameras]).check_output(out.parent)
    cam = next((c for c in ctx.settings.cameras if c.camera_id == camera), None)
    if cam is None:
        typer.secho(f"Camera {camera} is not in {site}.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    import datetime as _dt

    from parallax.core.sitetime import to_ts

    start_ts = to_ts(_dt.datetime.fromisoformat(str(cam.start_time))) + cam.clock_offset_s
    descriptions: dict[str, str] = {}
    if run is not None and (Path(run) / "labels" / "machine" / "description.jsonl").exists():
        for line in (Path(run) / "labels" / "machine" / "description.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            tid = (row.get("source") or {}).get("tracklet_id")
            if tid and row.get("text"):
                descriptions[tid] = str(row["text"])
    ref = make_clip(ctx, camera, start_ts + start_s, start_ts + end_s, None, None, describe=descriptions, max_seconds=max(60.0, end_s - start_s))
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ctx.store.evidence_path(ref), out)
    typer.echo(f"annotated video written to {out} ({len(descriptions)} descriptions drawn)")


@annotate_app.command("cvat-push")
def cvat_push_cmd(
    video: Path = typer.Option(..., "--video", help="Source video. Opened for reading only"),
    clip_id: str = typer.Option(..., "--clip-id"),
    mot: Path = typer.Option(..., "--mot", help="Stage 1 tracks as a MOT file written by the annotators"),
    work: Path = typer.Option(..., "--work", help="Work area for proxies and CVAT files. Must be outside the footage root"),
    start_s: float = typer.Option(0.0, "--start-s"),
    end_s: float = typer.Option(0.0, "--end-s", help="0 means to the end of the video"),
    annotator: str = typer.Option("unknown", "--annotator", help="Name of the annotator that produced the MOT file, recorded as provenance"),
    fmt: str = typer.Option("xml", "--format", help="xml (CVAT for video 1.1, ids preserved by attribute) or mot (MOT 1.1)"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Write a proxy clip and the Stage 1 tracks, create a CVAT task and upload them."""
    from parallax.pipelines.annotation import cvat as cv
    from parallax.pipelines.data.annotate import read_mot
    from parallax.pipelines.data.common import sha256_file
    from parallax.pipelines.data.video import probe

    ctx = _ctx(site)
    info = probe(video)
    fps = info.get("fps") or 25.0
    n = info.get("frame_count_header") or 0
    end = end_s or n / fps
    clip = {"clip_id": clip_id, "video_id": video.stem, "start_s": start_s, "end_s": end, "fps": fps,
            "start_frame": int(start_s * fps), "end_frame": int(end * fps)}
    try:
        client = cv.CvatClient(**vars(cv.resolve_config(ctx.settings)))
        manifest = cv.prepare_clip(clip, video, read_mot(mot), work, ctx.store, ctx.log,
                                   {"annotator": annotator, "mot_sha256": sha256_file(mot)},
                                   max_width=ctx.settings.annotation.cvat.proxy_width, label=ctx.settings.annotation.cvat.label)
        task = cv.push_clip(client, manifest, work, ctx.store, ctx.log, cv.XML_FORMAT if fmt == "xml" else cv.MOT_FORMAT)
    except Exception as e:  # noqa: BLE001 - report any refusal or CVAT error to the person at the terminal
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(f"CVAT task {task} created for clip {clip_id} at {ctx.settings.annotation.cvat.base_url}/tasks/{task}")


@annotate_app.command("cvat-pull")
def cvat_pull_cmd(
    clip_id: str = typer.Option(..., "--clip-id"),
    reviewer: str = typer.Option("", "--reviewer", help="Pseudonym of the person who corrected the task"),
    site: str = typer.Option(DEFAULT_SITE, "--site"),
) -> None:
    """Export the corrected task from CVAT and write the tracks to the store."""
    from parallax.pipelines.annotation import cvat as cv

    ctx = _ctx(site)
    try:
        client = cv.CvatClient(**vars(cv.resolve_config(ctx.settings)))
        summary = cv.import_corrected(client, clip_id, ctx.store, ctx.log, reviewer)
    except Exception as e:  # noqa: BLE001
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(json.dumps(summary))


@annotate_app.command("gsam2-kaggle")
def gsam2_kaggle_cmd(
    clip: Path = typer.Option(..., "--clip", help="A clip from a PUBLIC dataset"),
    clip_id: str = typer.Option(..., "--clip-id"),
    data_source: str = typer.Option(..., "--data-source", help="Name and licence of the public dataset, written into the run report"),
    public: bool = typer.Option(False, "--public", help="Confirm the clip is from a public dataset. Campus footage is refused"),
    clip_slug: str = typer.Option("tamkeensara/parallax-gsam2-clip", "--clip-slug"),
    code_slug: str = typer.Option("tamkeensara/parallax-code", "--code-slug"),
    kernel_slug: str = typer.Option("tamkeensara/parallax-gsam2", "--kernel-slug"),
    prompts: str = typer.Option("person.", "--prompts", help='For example "person. bag."'),
    max_frames: int = typer.Option(150, "--max-frames"),
    out: Path = typer.Option(Path("runs/kaggle/gsam2"), "--out"),
) -> None:
    """Run the Grounded SAM 2 annotator on one public clip on a Kaggle GPU and download the tracks and the run report."""
    from parallax.pipelines.data.grounded_sam2_kaggle import PublicDataOnly, run_remote

    try:
        res = run_remote(clip, clip_id, data_source, "public" if public else "campus", clip_slug, code_slug, kernel_slug, out,
                         prompts=prompts, max_frames=max_frames)
    except PublicDataOnly as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(json.dumps(res, indent=2))
