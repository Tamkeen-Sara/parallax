"""Cut the 30 second clips of the schedule (docs/gt/BUILD_SPEC.md, task T7).

Source files are opened read only. Each clip is decoded from the keyframe before its start and re-encoded to H.264
(preset veryfast, CRF 20) at the original frame rate and size, so the on-screen clock stays readable. A clip that
runs over two files is joined from both. Session items are not cut: their JSON says which files and offsets to watch.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

from parallax.core.footage import compare_snapshots, snapshot_tree
from parallax.pipelines.gt.common import CAMPUS_TZ, GtError, parse_when, safe_output


@dataclass
class Source:
    video_id: str
    rel_path: str
    start: float      # unix time of the file's first frame (recorded clock)
    duration: float


def sources_by_camera(inventory: list[dict[str, str]]) -> dict[str, list[Source]]:
    out: dict[str, list[Source]] = {}
    for r in inventory:
        if r.get("start_iso") and r.get("duration_s") and r.get("class") != "unusable":
            out.setdefault(r["camera"], []).append(Source(r["video_id"], r["rel_path"], parse_when(r["start_iso"]).timestamp(), float(r["duration_s"])))
    for v in out.values():
        v.sort(key=lambda s: s.start)
    return out


def item_times(item: dict[str, str]) -> tuple[float, float]:
    day = item["date"]
    a = datetime.fromisoformat(f"{day}T{item['start']}").replace(tzinfo=CAMPUS_TZ)
    b = datetime.fromisoformat(f"{day}T{item['end']}").replace(tzinfo=CAMPUS_TZ)
    return a.timestamp(), (b if b > a else b + timedelta(days=1)).timestamp()


def pieces(sources: list[Source], a: float, b: float) -> list[tuple[Source, float, float]]:
    """(file, from offset, to offset) parts that make up [a, b]."""
    out = []
    covered = a  # duplicate or overlapping recordings must not repeat a stretch
    for s in sorted(sources, key=lambda s: s.start):
        lo, hi = max(covered, s.start), min(b, s.start + s.duration)
        if hi - lo > 0.05:
            out.append((s, lo - s.start, hi - s.start))
            covered = hi
    return out


def decode_span(path: Path, from_s: float, to_s: float, with_time: bool = False) -> Iterator[Any]:
    """Frames whose time from the start of the file is in [from_s, to_s); with_time yields (seconds, frame)."""
    import av

    # Some recorder files have a sparse seek index, so a backward seek can land after the
    # requested time. Seek earlier by a growing margin until the first frame precedes it.
    for margin in (0.0, 30.0, 120.0, 600.0, None):
        with av.open(str(path), mode="r") as container:
            stream = container.streams.video[0]
            tb = float(stream.time_base)
            origin = stream.start_time or 0
            if margin is not None:
                container.seek(origin + int(max(0.0, from_s - 0.01 - margin) / tb), stream=stream, backward=True, any_frame=False)
            first = True
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                t = (frame.pts - origin) * tb
                if first:
                    first = False
                    if t > from_s + 0.5 and margin is not None:
                        break  # landed too late; retry with a larger margin
                if t < from_s - 1e-3:
                    continue
                if t >= to_s - 1e-3:
                    return
                yield (t, frame) if with_time else frame
            else:
                return


def frame_rate(path: Path) -> Fraction:
    import av

    with av.open(str(path), mode="r") as container:
        rate = container.streams.video[0].average_rate
    return Fraction(rate).limit_denominator(1001) if rate else Fraction(25, 1)


def write_clip(parts: list[tuple[Source, float, float]], root: Path, dest: Path, fps: float | None = None) -> int:
    """Encode the parts into one MP4. Returns the number of frames written.

    With fps the clip is resampled to that rate: frame k of the clip is the first source frame at or after k / fps
    seconds, so frame numbers map to time as k / fps.
    """
    import av

    rate = Fraction(fps).limit_denominator(1000) if fps else frame_rate(root / parts[0][0].rel_path)
    tmp = dest.with_suffix(".part.mp4")
    frames = 0
    try:
        with av.open(str(tmp), mode="w") as out:
            stream = None
            elapsed = 0.0  # clip time at the start of this part
            for source, lo, hi in parts:
                for t, frame in decode_span(root / source.rel_path, lo, hi, with_time=True):
                    if fps and elapsed + (t - lo) < frames / fps - 1e-3:
                        continue  # resampling: skip source frames until the next output time
                    if stream is None:
                        stream = out.add_stream("libx264", rate=rate)
                        stream.width, stream.height = frame.width - frame.width % 2, frame.height - frame.height % 2
                        stream.pix_fmt = "yuv420p"
                        stream.options = {"preset": "veryfast", "crf": "20"}
                    picture = frame.reformat(width=stream.width, height=stream.height, format="yuv420p")
                    picture.pts = frames
                    picture.time_base = Fraction(rate.denominator, rate.numerator)
                    for packet in stream.encode(picture):
                        out.mux(packet)
                    frames += 1
                elapsed += hi - lo
            if stream is None:
                raise GtError(f"no frames found for {dest.name}")
            for packet in stream.encode():
                out.mux(packet)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return frames


def cut_schedule(schedule: list[dict[str, str]], inventory: list[dict[str, str]], root: Path, out_dir: str | Path,
                 only: set[str] | None = None, force: bool = False, progress=print, fps: float | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    out = safe_output(out_dir, root)
    out.mkdir(parents=True, exist_ok=True)
    sources = sources_by_camera(inventory)
    before = snapshot_tree(root)
    done, skipped, failed = [], [], []
    # Doubles come last so the original they copy already exists.
    for item in sorted(schedule, key=lambda r: (r["type"] == "double", r["item_id"])):
        iid = item["item_id"]
        if only and iid not in only:
            continue
        a, b = item_times(item)
        parts = pieces(sources.get(item["camera"], []), a, b)
        meta = {"item_id": iid, "type": item["type"], "camera": item["camera"], "date": item["date"], "on_screen_start": item["start"],
                "duration_s": round(b - a, 2), "sources": [{"video_id": s.video_id, "file": s.rel_path, "offset_s": round(lo, 2), "end_s": round(hi, 2)}
                                                           for s, lo, hi in parts]}
        try:
            if not parts:
                raise GtError("no usable source file covers this item")
            if item["type"] == "session":
                (out / f"{iid}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                skipped.append(iid)
                continue
            dest = out / f"{iid}.mp4"
            if dest.exists() and not force:
                skipped.append(iid)
                continue
            original = out / f"{item.get('double_of')}.mp4" if item["type"] == "double" else None
            if original and original.exists():
                shutil.copyfile(original, dest)  # the second copy is the same clip, under its own name
                meta["copy_of"] = item["double_of"]
            else:
                meta["frames"] = write_clip(parts, root, dest, fps=fps)
                meta["fps"] = fps or "source"
            (out / f"{iid}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            done.append(iid)
            progress(f"cut {iid} ({len(done)})")
        except Exception as e:  # one broken source must not stop the rest; it is reported
            failed.append((iid, f"{type(e).__name__}"))
            progress(f"FAILED {iid}: {type(e).__name__}")
    integrity = compare_snapshots(before, snapshot_tree(root))
    return {"cut": done, "skipped": skipped, "failed": failed, "unchanged": integrity.unchanged, "out": str(out)}
