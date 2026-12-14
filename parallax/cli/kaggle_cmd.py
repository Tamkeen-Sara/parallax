"""``parallax kaggle``: run any notebook on Kaggle, and publish derived public datasets."""

from __future__ import annotations

from typing import Optional

import typer

kaggle_app = typer.Typer(help="Run notebooks on Kaggle and publish derived public datasets.", no_args_is_help=True)
dataset_app = typer.Typer(help="Derived public datasets on Kaggle (private by default).", no_args_is_help=True)
kaggle_app.add_typer(dataset_app, name="dataset")


def _fail(e: Exception) -> None:
    typer.secho(str(e), fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


@kaggle_app.command("run")
def run(
    notebook: str = typer.Argument(..., help="Notebook (.ipynb) or script (.py) to run"),
    datasets: str = typer.Option("", "--datasets", help="Comma separated Kaggle dataset slugs to attach, such as owner/a,owner/b"),
    gpu: bool = typer.Option(False, "--gpu/--no-gpu", help="Run on a GPU"),
    kernels: str = typer.Option("", "--kernels", help="Comma separated owner/kernel whose output to attach as input, such as owner/meva-site-a"),
    download: Optional[str] = typer.Option(None, "--download", help="Regular expression: download only matching output files (the log always comes); default everything"),
    internet: bool = typer.Option(True, "--internet/--no-internet", help="Allow Internet in the run"),
    out: Optional[str] = typer.Option(None, "--out", help="Local folder for the record and output; default runs/kaggle/<notebook name>"),
    slug: Optional[str] = typer.Option(None, "--slug", help="Kernel owner/name; default <signed in user>/<notebook name>"),
    code_dataset: Optional[str] = typer.Option(None, "--code-dataset", help="Private dataset for the code wheel; default <signed in user>/parallax-code"),
    include_uncommitted: bool = typer.Option(False, "--include-uncommitted", help="Ship the working tree, edits included, instead of the current commit"),
    poll_seconds: float = typer.Option(30.0, "--poll-seconds"),
    timeout_hours: float = typer.Option(12.0, "--timeout-hours"),
    accelerator: str = typer.Option("NvidiaTeslaT4", "--accelerator", help="GPU type to ask for first: NvidiaTeslaT4 or NvidiaTeslaP100"),
    queue_failover_min: float = typer.Option(10.0, "--queue-failover-min", help="Minutes in the queue before the run is pushed again on the other GPU; 0 turns it off"),
    max_pushes: int = typer.Option(3, "--max-pushes", help="Pushes in all, the first one included"),
) -> None:
    """Publish the code at the current commit, push the notebook, wait, download its output and write run.json."""
    from parallax.pipelines.training.kaggle import KaggleError
    from parallax.pipelines.training.kaggle_runner import run_notebook

    def show(status: str, elapsed: float) -> None:
        typer.echo(f"[{elapsed / 60:6.1f} min] {status}")

    try:
        rec = run_notebook(notebook, [d.strip() for d in datasets.split(",") if d.strip()], gpu=gpu, internet=internet, out=out,
                           kernel_sources=[k.strip() for k in kernels.split(",") if k.strip()], file_pattern=download,
                           slug=slug, code_dataset=code_dataset, include_uncommitted=include_uncommitted,
                           poll_seconds=poll_seconds, timeout=timeout_hours * 3600, on_status=show,
                           accelerator=accelerator, queue_failover_s=queue_failover_min * 60, max_pushes=max_pushes)
    except KaggleError as e:
        _fail(e)
        return
    typer.echo(f"{rec['kernel']} version {rec.get('kernel_version')} {rec['status']} in {rec['duration_s'] / 60:.1f} min "
               f"at commit {str(rec.get('commit'))[:10]}; {len(rec['files'])} files in {rec['out_dir']}/output")


@kaggle_app.command("wait")
def wait_cmd(
    out: str = typer.Option(..., "--out", help="Folder of the run, holding its run.json"),
    slug: Optional[str] = typer.Option(None, "--slug", help="Kernel owner/name, when it differs from the record"),
    poll_seconds: float = typer.Option(30.0, "--poll-seconds"),
) -> None:
    """Follow a run that is already on Kaggle to the end: wait, fetch its output and complete run.json."""
    from parallax.pipelines.training.kaggle import KaggleError
    from parallax.pipelines.training.kaggle_runner import resume

    try:
        rec = resume(out, slug, poll_seconds=poll_seconds, on_status=lambda s, e: typer.echo(f"[{e / 60:6.1f} min] {s}"))
    except KaggleError as e:
        _fail(e)
        return
    typer.echo(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {rec['out_dir']}/output")


def _publish(action: str, folder: str, slug: str, data_class: str, private: bool, message: str, licence: str) -> None:
    from parallax.pipelines.training.kaggle import KaggleError
    from parallax.pipelines.training.kaggle_runner import publish_dataset

    try:
        res = publish_dataset(action, folder, slug, data_class, private=private, message=message, licence=licence)
    except KaggleError as e:
        _fail(e)
        return
    vis = "" if res["private"] is None else (" (private)" if res["private"] else " (public)")
    typer.echo(f"{res['slug']}: {action}d from {res['folder']}{vis}, {res['files']} files.")


DATA_CLASS = typer.Option(..., "--data-class", help="Must be public: campus data never goes to Kaggle")


@dataset_app.command("create")
def dataset_create(
    folder: str = typer.Argument(..., help="Folder of derived public data"),
    slug: str = typer.Option(..., "--slug", help="owner/name"),
    data_class: str = DATA_CLASS,
    private: bool = typer.Option(True, "--private/--public", help="Private by default"),
    licence: str = typer.Option("other", "--licence", help="Kaggle licence name written to a new dataset-metadata.json, such as CC-BY-4.0"),
) -> None:
    """Create a Kaggle dataset from a folder."""
    _publish("create", folder, slug, data_class, private, "", licence)


@dataset_app.command("version")
def dataset_version(
    folder: str = typer.Argument(..., help="Folder of derived public data"),
    slug: str = typer.Option(..., "--slug", help="owner/name"),
    data_class: str = DATA_CLASS,
    message: str = typer.Option("new version", "-m", "--message"),
) -> None:
    """Publish a new version of a Kaggle dataset from a folder."""
    _publish("version", folder, slug, data_class, True, message, "other")
