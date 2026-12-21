"""Cut a fixed time window out of one or more campus footage files and concatenate the result.

The campus footage share is the only copy and is read only. This script only reads container
headers and stream data through ffmpeg (never decodes or re-encodes, so it is fast and exact to
the keyframe), snapshots the footage tree before and after the run, and refuses any output path
inside a footage root, the same protections ``FootageGuard`` gives every other reader of the
share.

Each input file is given as "<path>|<trim_start_s>|<trim_duration_s>", trimmed relative to its
own start, in source order; ffmpeg's concat demuxer stitches the trimmed pieces into one file at
the given output path, then the clips are deleted.

Example, two files trimmed and joined into one hour-long clip:

    python scripts/extract_campus_clip.py --footage-root "\\\\10.3.16.75\\mfrazabsds23" \
        --out data/Footage/campus_gpu_f08_20260917_0930_1030.mp4 \
        "SEECS UG CR Outside/September/17 Sep 2026/SEECS-CR-Outside_IAEC_Corridors_&_SEECS_Outside_20260917092240_20260917102440_1405291259.mp4|440|3280.697" \
        "SEECS UG CR Outside/September/17 Sep 2026/SEECS-CR-Outside_IAEC_Corridors_&_SEECS_Outside_20260917102440_20260917113213_1405424684.mp4|0|320"
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parallax.core.footage import FootageGuard, snapshot_tree, compare_snapshots  # noqa: E402


def parse_segment(spec: str) -> tuple[str, float, float]:
    rel, start_s, duration_s = spec.rsplit("|", 2)
    return rel, float(start_s), float(duration_s)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--footage-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("segments", nargs="+", help='"<relative path under the footage root>|<trim start s>|<trim duration s>"')
    args = parser.parse_args()

    guard = FootageGuard.for_roots([args.footage_root])
    out_path = guard.check_output(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    before = snapshot_tree(args.footage_root)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        trimmed_paths = []
        for i, spec in enumerate(args.segments):
            rel, start_s, duration_s = parse_segment(spec)
            src = Path(args.footage_root) / rel
            dst = tmp_dir / f"part{i:03d}.mp4"
            # Video only: the recorders on this share mux a pcm_mulaw audio track that mp4 cannot
            # hold without re-encoding, and the clip is always played back muted, so it is dropped.
            subprocess.run(
                ["ffmpeg", "-y", "-ss", str(start_s), "-i", str(src), "-t", str(duration_s), "-an", "-c", "copy", str(dst)],
                check=True,
                capture_output=True,
            )
            trimmed_paths.append(dst)

        if len(trimmed_paths) == 1:
            trimmed_paths[0].replace(out_path)
        else:
            concat_list = tmp_dir / "concat.txt"
            concat_list.write_text(
                "\n".join(f"file '{p.as_posix()}'" for p in trimmed_paths), encoding="utf-8"
            )
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(out_path)],
                check=True,
                capture_output=True,
            )

    after = snapshot_tree(args.footage_root)
    report = compare_snapshots(before, after)
    if not report.unchanged:
        print(f"WARNING: footage tree changed during this run: {report.to_dict()}", file=sys.stderr)
        return 1

    print(f"wrote {out_path}, footage folder unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
