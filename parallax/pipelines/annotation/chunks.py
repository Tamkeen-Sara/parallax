"""The chunk captioner: short descriptions of pieces of a clip, for the Event Record's ``chunks`` field.

The Event Record has three levels (``event_record.py``). The third, ``chunks``, holds one short
description for each 5 to 30 second piece of a clip, written by a local vision language model
from a few frames sampled inside the piece. Nothing wrote it until this module. The step is a
batch, like the other model steps, because the models run on Kaggle GPUs for public data and on
the lab workstation for campus data:

1. ``plan_chunks`` cuts a clip into pieces and ``export_batch`` (with ``extra_fields``) stores
   the sampled frames of each piece in the batch folder, with a ``chunk_plan`` per record.
2. ``caption_batch`` shows each piece's frames to the captioner with a fixed prompt and writes one
   line per piece to ``chunks.jsonl``. It appends as it goes and skips pieces already captioned,
   so a run that stopped can be started again and continues where it stopped.
3. ``attach_chunks`` writes the captions into a record's ``chunks`` field. The record id is a
   hash of the content, so a record with captions has a new id, and the same captions always
   give the same id on Kaggle and on the workstation.

Captions only describe actions and objects; the prompt forbids faces, identity, emotion and
intent, as the project rules require.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable, Optional, Protocol

import cv2

from parallax.pipelines.annotation.backends import CampusDataRefused, check_location
from parallax.pipelines.annotation.event_record import build_record
from parallax.pipelines.data.common import read_jsonl

log = logging.getLogger("parallax.chunks")

CAPTION_PROMPT = "chunk_caption.txt"
MIN_CHUNK_S = 2.0
MAX_CAPTION_CHARS = 600


class Captioner(Protocol):
    name: str

    def caption(self, images: list[Any], start_s: float, end_s: float) -> str:  # pragma: no cover
        ...


def plan_chunks(duration_s: float, chunk_s: float = 5.0) -> list[tuple[float, float]]:
    """Cut ``[0, duration_s)`` into pieces of ``chunk_s`` seconds.

    A last piece shorter than ``MIN_CHUNK_S`` is merged into the previous one, so no piece is too
    short to describe, and a clip shorter than one piece is a single piece.
    """
    if duration_s <= 0 or chunk_s <= 0:
        return []
    cuts: list[list[float]] = []
    t = 0.0
    while t < duration_s - 1e-9:
        cuts.append([t, min(t + chunk_s, duration_s)])
        t += chunk_s
    if len(cuts) > 1 and cuts[-1][1] - cuts[-1][0] < MIN_CHUNK_S:
        last = cuts.pop()
        cuts[-1][1] = last[1]
    return [(round(a, 3), round(b, 3)) for a, b in cuts]


def frame_times(start_s: float, end_s: float, n: int) -> list[float]:
    """``n`` times spread evenly through a piece, each at the middle of an equal slice."""
    step = (end_s - start_s) / n
    return [round(start_s + step * (i + 0.5), 3) for i in range(n)]


def sample_frames(video_path: str | Path, times_s: Iterable[float], max_width: int = 640) -> list[Any]:
    """Read the frames nearest the given times. The video is only read, never written."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out = []
        for t in times_s:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, int(round(t * fps))), max(0, n - 1)))
            ok, img = cap.read()
            if not ok:
                continue
            if img.shape[1] > max_width:
                scale = max_width / img.shape[1]
                img = cv2.resize(img, (max_width, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            out.append(img)
        return out
    finally:
        cap.release()


def prompt_version(prompt_path: str | Path) -> str:
    return hashlib.sha256(Path(prompt_path).read_bytes()).hexdigest()[:12]


def render_caption_prompt(prompt_path: str | Path, start_s: float, end_s: float) -> str:
    text = Path(prompt_path).read_text(encoding="utf-8")
    return text.replace("{chunk_seconds}", f"{end_s - start_s:.0f}")


class TransformersCaptioner:
    """Captions with a vision language model loaded by the transformers backend (Qwen3-VL on Kaggle)."""

    def __init__(self, backend: Any, model: str, prompt_path: str | Path, max_tokens: int = 120):
        self.backend, self.model_name, self.prompt_path, self.max_tokens = backend, model, prompt_path, max_tokens
        self.name = model

    def caption(self, images: list[Any], start_s: float, end_s: float) -> str:
        text = self.backend.complete(self.model_name, render_caption_prompt(self.prompt_path, start_s, end_s), images, self.max_tokens)
        return " ".join(text.split())[:MAX_CAPTION_CHARS]


def _done_keys(path: Path) -> set[tuple[str, int]]:
    return {(r["record_id"], int(r["index"])) for r in read_jsonl(path)} if path.exists() else set()


def caption_batch(batch_dir: str | Path, out_path: str | Path, captioner: Captioner, prompt_version_id: str = "",
                  resume_paths: Iterable[str | Path] = ()) -> dict[str, int]:
    """Caption every piece in the batch's records and append one line per piece to ``out_path``.

    Pieces already present in ``out_path`` or in any of ``resume_paths`` (an earlier, partial
    ``chunks.jsonl``) are skipped, which makes the step resumable. Earlier lines are copied into
    ``out_path`` so that file is always complete. Campus records are refused as in every Kaggle step.
    """
    d = Path(batch_dir)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.touch()
    done = _done_keys(out)
    for p in map(Path, resume_paths):
        if p.exists() and p.resolve() != out.resolve():
            with out.open("a", encoding="utf-8") as f:
                for r in read_jsonl(p):
                    key = (r["record_id"], int(r["index"]))
                    if key not in done:
                        f.write(json.dumps(r, sort_keys=True) + "\n")
                        done.add(key)
    counts = {"captioned": 0, "skipped_done": 0, "refused": 0, "no_frames": 0}
    rows = read_jsonl(d / "records.jsonl")
    total = sum(len(r.get("chunk_plan") or []) for r in rows)
    t0 = time.time()
    for r in rows:
        for piece in r.get("chunk_plan") or []:
            key = (r["record_id"], int(piece["index"]))
            if key in done:
                counts["skipped_done"] += 1
                continue
            try:
                check_location(r)
                if r.get("data_class") != "public":
                    raise CampusDataRefused(f"record {r['record_id']} is not public")
            except CampusDataRefused:
                counts["refused"] += 1
                continue
            imgs = [cv2.imread(str(d / f)) for f in piece["images"]]
            imgs = [i for i in imgs if i is not None]
            if not imgs:
                counts["no_frames"] += 1
                log.warning("chunk_no_frames record=%s piece=%s", r["record_id"], piece["index"])
                continue
            text = captioner.caption(imgs, piece["start_s"], piece["end_s"])
            line = {"record_id": r["record_id"], "index": int(piece["index"]), "start_s": piece["start_s"],
                    "end_s": piece["end_s"], "text": text, "model": captioner.name, "prompt_version": prompt_version_id}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, sort_keys=True) + "\n")
            done.add(key)
            counts["captioned"] += 1
            if counts["captioned"] == 1 or counts["captioned"] % 10 == 0:
                log.info("chunk_progress done=%d of %d elapsed_s=%.0f", len(done), total, time.time() - t0)
    log.info("chunk_done %s", json.dumps(counts))
    return counts


def attach_chunks(record: dict[str, Any], captions: list[dict[str, Any]]) -> dict[str, Any]:
    """The record with its ``chunks`` field filled, as a new record with a new id.

    ``captions`` are caption lines of this record (as written by ``caption_batch``). The unit,
    scene, tracks and every other field are unchanged, and ``built_by`` says which model and
    prompt wrote the chunks and which record they were added to, so the text is traceable. A
    record with no captions is returned unchanged.
    """
    if not captions:
        return record
    chunks = [{"index": c["index"], "start_s": c["start_s"], "end_s": c["end_s"], "text": c["text"]}
              for c in sorted(captions, key=lambda c: c["index"])]
    built_by = {**record.get("built_by", {}), "chunks": {"model": captions[0].get("model", ""),
                                                          "prompt_version": captions[0].get("prompt_version", ""),
                                                          "source_record_id": record["record_id"]}}
    return build_record(record["unit"]["kind"], record["unit"]["refs"], record["scene"], record["tracks"],
                        record["data_class"], record["dataset"], objects=record.get("objects", ()), chunks=chunks,
                        pair=record.get("pair"), built_by=built_by)


def captions_by_record(captions_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for c in read_jsonl(captions_path):
        out.setdefault(c["record_id"], []).append(c)
    return out


def attach_all(records: list[dict[str, Any]], captions_path: str | Path) -> list[dict[str, Any]]:
    """Attach the captions in a ``chunks.jsonl`` to each record that has some, keeping order."""
    by_record = captions_by_record(captions_path)
    return [attach_chunks(r, by_record.get(r["record_id"], [])) for r in records]


class ChunkSampler:
    """Supplies the sampled frames and the ``chunk_plan`` of each clip record to ``export_batch``.

    A clip record's first reference is ``{video_id, start_s, end_s}`` (campus footage is analysed
    by reference, so frames are read from the video only now). ``images`` is passed as the batch's
    image provider and ``extra_fields`` as its extra fields hook; the two stay aligned because the
    sampler remembers how many frames each piece produced. Piece times in the plan are relative
    to the start of the clip.
    """

    def __init__(self, video_path_of: Any, chunk_s: float = 5.0, frames_per_chunk: int = 4, max_width: int = 640):
        self.video_path_of, self.chunk_s, self.n, self.max_width = video_path_of, chunk_s, frames_per_chunk, max_width
        self._plans: dict[str, list[tuple[float, float, int]]] = {}

    def images(self, record: dict[str, Any]) -> list[Any]:
        ref = record["unit"]["refs"][0]
        path = self.video_path_of(ref)
        t0 = float(ref["start_s"])
        frames: list[Any] = []
        plan = []
        for a, b in plan_chunks(float(ref["end_s"]) - t0, self.chunk_s):
            got = sample_frames(path, frame_times(t0 + a, t0 + b, self.n), self.max_width)
            frames.extend(got)
            plan.append((a, b, len(got)))
        self._plans[record["record_id"]] = plan
        return frames

    def extra_fields(self, record: dict[str, Any], files: list[str]) -> dict[str, Any]:
        pieces, at = [], 0
        for i, (a, b, k) in enumerate(self._plans.get(record["record_id"], [])):
            pieces.append({"index": i, "start_s": a, "end_s": b, "images": files[at:at + k]})
            at += k
        return {"chunk_plan": pieces}


class FixedCaptioner:
    """A recorded backend for tests: returns the same canned text for every piece and counts calls."""

    def __init__(self, text: str = "One person walks across the frame and nothing else happens.", name: str = "recorded"):
        self.text, self.name, self.calls = text, name, 0

    def caption(self, images: list[Any], start_s: float, end_s: float) -> str:
        self.calls += 1
        return self.text
