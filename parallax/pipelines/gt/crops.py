"""Person crops for identity linking (docs/gt/BUILD_SPEC.md, task T8), run after each finished item.

From a "CVAT for video 1.1" export and its clip, three to five crops per local id are written into
<gallery_root>/<session_id>/<local_id>_<n>.jpg with a meta.csv. Frames are chosen by visibility (visible first),
then box size, then least overlap with other people. Verified keyframes are preferred, because interpolated boxes are
estimates, and crops are kept at least a second apart so they are not copies of one moment.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parallax.pipelines.gt.common import GtError, read_csv, safe_output, write_csv

MIN_CROPS, MAX_CROPS = 3, 5
META_COLUMNS = ["date", "camera", "session_id", "local_id", "item_id", "frame", "visibility", "box", "file"]
VISIBILITY_RANK = {"visible": 0, "partly_hidden": 1, "mostly_hidden": 2}


@dataclass
class Box:
    local_id: str
    frame: int
    x1: float
    y1: float
    x2: float
    y2: float
    visibility: str
    keyframe: bool

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def parse_export(xml_text: str) -> tuple[list[Box], tuple[int, int], int]:
    """Person boxes (not outside the frame) with their local id and visibility, and the original frame size."""
    root = ET.fromstring(xml_text)
    size = root.find(".//original_size")
    wh = (int(size.findtext("width")), int(size.findtext("height"))) if size is not None else (0, 0)
    boxes: list[Box] = []
    unnamed = 0
    for track in root.findall("track"):
        if track.get("label") != "person":
            continue
        rows = track.findall("box")
        attrs = [{a.get("name"): (a.text or "").strip() for a in b.findall("attribute")} for b in rows]
        local = next((a.get("local_id") for a in attrs if a.get("local_id")), "")
        if not local:
            unnamed += 1
            continue
        for b, a in zip(rows, attrs):
            if b.get("outside") == "1":
                continue
            boxes.append(Box(local.upper(), int(b.get("frame")), float(b.get("xtl")), float(b.get("ytl")), float(b.get("xbr")), float(b.get("ybr")),
                             a.get("visibility") or "visible", b.get("keyframe") == "1"))
    return boxes, wh, unnamed


def iou(a: Box, b: Box) -> float:
    w = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    h = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = w * h
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def choose_for(person: list[Box], everyone: list[Box], want: int, fps: float) -> list[Box]:
    """The best `want` boxes of one local id, at least a second apart where possible."""
    others: dict[int, list[Box]] = {}
    for b in everyone:
        others.setdefault(b.frame, []).append(b)

    def overlap(b: Box) -> float:
        return max((iou(b, o) for o in others.get(b.frame, []) if o.local_id != b.local_id), default=0.0)

    verified = [b for b in person if b.keyframe]
    pool = verified if len(verified) >= MIN_CROPS else person
    ranked = sorted(pool, key=lambda b: (VISIBILITY_RANK.get(b.visibility, 3), -b.area, round(overlap(b), 3), b.frame))
    chosen: list[Box] = []
    for gap in (max(1.0, fps), max(1.0, fps / 4), 1.0):  # relax the spacing only if too few crops fit
        for b in ranked:
            if len(chosen) >= want:
                break
            if all(abs(b.frame - c.frame) >= gap for c in chosen):
                chosen.append(b)
        if len(chosen) >= min(MIN_CROPS, want):
            break
    return chosen


def read_frames(clip: Path, wanted: set[int]) -> tuple[dict[int, Any], float]:
    import av

    out = {}
    with av.open(str(clip)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 25)
        for i, frame in enumerate(container.decode(stream)):
            if i in wanted:
                out[i] = frame.to_ndarray(format="bgr24")
            if wanted and i >= max(wanted):
                break
    return out, fps


def clip_fps(clip: Path) -> float:
    import av

    with av.open(str(clip)) as container:
        return float(container.streams.video[0].average_rate or 25)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def export_crops(xml_text: str, clip: Path, gallery_root: str | Path, item: dict[str, str], footage_root: str | Path | None = None) -> dict[str, Any]:
    """Write the crops of one finished item. Running it again for the same item replaces that item's crops."""
    import cv2

    session = item.get("session_id") or item["item_id"]
    folder = safe_output(Path(gallery_root) / _safe(session), footage_root)
    folder.mkdir(parents=True, exist_ok=True)
    boxes, (w, h), unnamed = parse_export(xml_text)
    if not boxes:
        raise GtError("the export holds no person track with a local_id")
    meta_path = folder / "meta.csv"
    meta = read_csv(meta_path) if meta_path.exists() else []
    for row in [r for r in meta if r["item_id"] == item["item_id"]]:
        (folder / row["file"]).unlink(missing_ok=True)
    meta = [r for r in meta if r["item_id"] != item["item_id"]]
    fps = clip_fps(clip)
    plan: list[Box] = []
    for local in sorted({b.local_id for b in boxes}):
        have = sum(1 for r in meta if r["local_id"] == local)
        want = MAX_CROPS - have
        if want > 0:
            plan += choose_for([b for b in boxes if b.local_id == local], boxes, want, fps)
    frames, _ = read_frames(clip, {b.frame for b in plan})
    written = 0
    counts: dict[str, int] = {}
    for b in sorted(plan, key=lambda b: (b.local_id, b.frame)):
        image = frames.get(b.frame)
        if image is None:
            continue
        sx, sy = (image.shape[1] / w, image.shape[0] / h) if w and h else (1.0, 1.0)
        x1, y1 = max(0, int(b.x1 * sx)), max(0, int(b.y1 * sy))
        x2, y2 = min(image.shape[1], int(round(b.x2 * sx))), min(image.shape[0], int(round(b.y2 * sy)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        n = counts.get(b.local_id, 0) + 1
        while (folder / f"{_safe(b.local_id)}_{n}.jpg").exists():
            n += 1
        counts[b.local_id] = n
        name = f"{_safe(b.local_id)}_{n}.jpg"
        ok, jpg = cv2.imencode(".jpg", image[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95])
        (folder / name).write_bytes(jpg.tobytes())
        written += 1
        meta.append({"date": item.get("date", ""), "camera": item.get("camera", ""), "session_id": session, "local_id": b.local_id,
                     "item_id": item["item_id"], "frame": b.frame, "visibility": b.visibility,
                     "box": f"{x1} {y1} {x2} {y2}", "file": name})
    write_csv(meta_path, sorted(meta, key=lambda r: (r["local_id"], r["file"])), META_COLUMNS)
    people = sorted({b.local_id for b in boxes})
    few = [p for p in people if sum(1 for r in meta if r["local_id"] == p) < MIN_CROPS]
    return {"folder": str(folder), "written": written, "people": len(people), "fewer_than_three": few, "unnamed_tracks": unnamed}
