"""``parallax spatial``: camera to camera transition times and trajectory evaluation (Phase A P3)."""

from __future__ import annotations

from typing import Optional

import typer

spatial_app = typer.Typer(help="Ground paths, camera transition times and their evaluation.", no_args_is_help=True)


@spatial_app.command("transitions")
def transitions(
    site: str = typer.Option(..., "--site", help="Site file whose store holds the tracks to learn from"),
    out: Optional[str] = typer.Option(None, "--out", help="Where to write the table; default the site's spatial.transitions_file"),
    key: str = typer.Option("global_id", "--key", help="Identity field: global_id (the platform's ids) or gt_identity (ground truth)"),
    max_gap_s: float = typer.Option(600.0, "--max-gap-s", help="Longer gaps are not direct walks between two cameras"),
    min_moves: int = typer.Option(3, "--min-moves", help="Moves a pair needs before its floor constrains Module 2"),
    ts_to: Optional[float] = typer.Option(None, "--ts-to", help="Learn only from tracks that start before this time, to keep a held out part"),
) -> None:
    """Learn the transit time of every camera pair from a site's tracks and write the table Module 2 reads."""
    from parallax.cli.data_cmd import load_context
    from parallax.spatial import transitions as tr

    ctx = load_context(site)
    dest = out or ctx.settings.spatial.transitions_file
    if not dest:
        typer.secho("the site sets no spatial.transitions_file; pass --out", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    docs = [d for d in ctx.store.query("tracklet", limit=10_000_000, newest_first=False) if ts_to is None or d["start_ts"] < ts_to]
    table = tr.learn(docs, key=key, max_gap_s=max_gap_s, min_moves=min_moves)
    table.update(site_id=ctx.settings.site, tracklets=len(docs), learned_before=ts_to)
    tr.save(table, dest)
    ctx.log.append("spatial_transitions_learned", "spatial", {"file": dest, "key": key, "pairs": len(table["pairs"]), "moves": table["moves"],
                                                              "tracklets": len(docs), "learned_before": ts_to})
    floors = sum(1 for r in table["pairs"] if r["floor_s"] is not None)
    typer.echo(f"{table['moves']} moves over {len(table['pairs'])} camera pairs from {len(docs)} tracklets; {floors} pairs have a floor; written to {dest}")


@spatial_app.command("evaluate")
def evaluate(
    site: str = typer.Option(..., "--site", help="Site file whose store holds the replayed tracks"),
    out: str = typer.Option("results/trajectory.json", "--out"),
    split_ts: Optional[float] = typer.Option(None, "--split-ts", help="Learn transits before this time and test after it; default the start of the second day"),
    match_radius_m: float = typer.Option(10.0, "--match-radius-m", help="A path farther than this from every GPS logger is not matched"),
) -> None:
    """Path error against the GPS truth and transition time error on held out moves; writes a results file."""
    import json
    from pathlib import Path

    from parallax.cli.data_cmd import load_context
    from parallax.spatial.evaluate import evaluate as run

    ctx = load_context(site)
    res = run(ctx, split_ts=split_ts, match_radius_m=match_radius_m)
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    ctx.log.append("spatial_evaluated", "spatial", {"out": out, "with_ground_path": res["with_ground_path"],
                                                    "matched": (res.get("path_error") or {}).get("matched")})
    pe, te = res.get("path_error"), res.get("transition_error")
    if pe:
        typer.echo(f"paths: {res['with_ground_path']} with ground paths, {pe['matched']} matched to GPS ({pe['matched_share']:.1%}, "
                   f"control {pe['control_matched_share']:.1%}); median error {pe['error_m']['median']} m")
    if te:
        typer.echo(f"transits: {te['predicted_moves']} of {te['held_out_moves']} held out moves predicted; "
                   f"median abs error {te['abs_error_s']['median']} s; {te['gps_confirmed_moves']} confirmed by GPS")
    typer.echo(f"written to {out}")
