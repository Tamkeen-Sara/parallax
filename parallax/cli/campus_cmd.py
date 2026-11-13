"""parallax campus: take a long campus video through the whole labelling pipeline with one command."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

campus_app = typer.Typer(help="Run a long campus video end to end.", no_args_is_help=True)


@campus_app.command("run")
def run_cmd(
    video: Path = typer.Option(..., "--video", help="The video file, 7 to 60 minutes. It is only read, never written or copied."),
    out: Path = typer.Option(..., "--out", "-o", help="Work folder for the results; must be outside the footage folder"),
    site: Path = typer.Option(Path("configs/sites/campus_real.yaml"), "--site", help="Site file whose model settings the run uses"),
    camera_id: str = typer.Option("cr01", "--camera-id", help="Camera id to record for this video"),
    window_minutes: float = typer.Option(10.0, "--window-minutes", help="Length of one resumable window"),
    sample_fps: Optional[float] = typer.Option(None, "--sample-fps", help="Frames per second to sample; the site file value when unset"),
    start_s: float = typer.Option(0.0, "--start-s", help="Start of the part to run, in seconds"),
    end_s: Optional[float] = typer.Option(None, "--end-s", help="End of the part to run, in seconds"),
    start_time: Optional[str] = typer.Option(None, "--start-time", help="Wall clock start of the recording, for example 2026-09-17T08:59:59"),
    vlm_base_url: Optional[str] = typer.Option(None, "--vlm-base-url", help="Vision model server on the lab network"),
    vlm_model: Optional[str] = typer.Option(None, "--vlm-model", help="Vision model name on that server"),
    plan_only: bool = typer.Option(False, "--plan-only", help="Print the plan, disk check and time estimate, then stop"),
) -> None:
    """Index, sample, perceive, label and queue one video in resumable windows. Run it again to continue a stopped run."""
    from parallax.core.footage import FootageWriteRefused
    from parallax.core.strict import StrictModelsError
    from parallax.pipelines.campus_run import CampusRunError, check_plan, make_plan, run_campus, timing_table

    try:
        if plan_only:
            plan = make_plan(str(video), camera_id, str(site), out, window_minutes * 60, sample_fps, start_s, end_s)
            check_plan(plan, out)
            for line in plan.lines():
                typer.echo(line)
            return
        state = run_campus(str(video), out, str(site), camera_id, window_minutes * 60, sample_fps, start_s, end_s, start_time,
                           vlm_base_url, vlm_model, say=typer.echo)
    except (CampusRunError, FootageWriteRefused, StrictModelsError) as e:
        typer.echo(f"Stopped: {e}")
        raise typer.Exit(1)
    typer.echo("")
    for line in timing_table(state):
        typer.echo(line)
    typer.echo("Finished." if state.get("finished") else "Not finished: run the same command again to continue.")
