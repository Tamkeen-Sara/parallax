"""Short descriptions of each tracklet by the local vision model, so search can find what no
attribute list names.

The text-image matcher and the PA-100K attributes know clothing, colours and a few bags. They have
no word for most of what an operator may ask about, such as "a person holding a cat", "someone with
an umbrella" or "a man carrying a box". This file asks the local vision model (Qwen3-VL-2B on the lab
machine, ``agent.vlm_base_url``) to describe each tracklet's thumbnail once: one sentence on what the
person wears, holds, carries and is doing, and the lists of things held and carried. Search then
matches the things a query names against these words.

Campus pixels go only to a model host on the lab network: ``check_egress`` refuses any other host on
a campus site. A description says what the person looks like and holds; it never names anyone and
says nothing about emotion or intent.
"""

from __future__ import annotations

import base64
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable, Optional

import numpy as np

from parallax.orchestrator.llm import check_egress

KIND = "caption"

PROMPT = (
    "The image is one person cut from a CCTV frame. Reply with one line of JSON only: "
    '{"caption": one short sentence on what the person is wearing, holding or carrying and doing, '
    '"holding": a list of the things in their hands or arms, "carrying": a list of bags or other things worn or carried}. '
    "Name only what is clearly visible. Do not guess who the person is."
)

# Words that describe nothing a query could ask for, dropped from the lists the model returns.
VAGUE = {"a hand", "hand", "hands", "object", "dark object", "something", "nothing", "none", "item", "items"}


class CaptionError(RuntimeError):
    """The vision model could not be reached or gave no usable description."""


def parse_caption(text: str) -> dict[str, Any]:
    """Read the model's answer into a caption and two lists of lower case words."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise CaptionError("the answer held no JSON object")
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise CaptionError(f"the answer was not valid JSON ({e.msg})") from e

    def items(key: str) -> list[str]:
        v = raw.get(key) or []
        if not isinstance(v, list):
            v = [v]
        out = []
        for x in v:
            w = re.sub(r"^(a|an|the|some)\s+", "", str(x).strip().lower())
            if w and w not in VAGUE:
                out.append(w)
        return sorted(set(out))

    caption = str(raw.get("caption") or "").strip()
    if not caption:
        raise CaptionError("the answer had no caption")
    return {"caption": caption, "holding": items("holding"), "carrying": items("carrying")}


def _stem(word: str) -> str:
    """A crude singular form, so "cats" finds "cat" and "boxes" finds "box"."""
    w = word.lower()
    for suffix, keep in (("ies", "y"), ("ses", "s"), ("xes", "x"), ("ches", "ch"), ("shes", "sh"), ("s", "")):
        if len(w) > len(suffix) + 2 and w.endswith(suffix) and not w.endswith("ss"):
            return w[: -len(suffix)] + keep
    return w


def words_of(doc: dict[str, Any]) -> set[str]:
    """Every word of a caption record, singular, for matching."""
    text = " ".join([doc.get("caption", ""), *doc.get("holding", []), *doc.get("carrying", [])]).lower()
    return {_stem(w) for w in re.findall(r"[a-z]+", text)}


def match(doc: Optional[dict[str, Any]], wanted: Iterable[Iterable[str]]) -> tuple[Optional[float], list[str]]:
    """Share of the wanted things a caption names, and the ones it named.

    ``wanted`` holds one group per thing the query asks for, each with its synonyms, for example
    ``[["cat", "kitten"], ["umbrella"]]``. A thing counts when any of its words is in the caption.
    None when the tracklet has no caption yet, so search can tell "not described" from "not seen"."""
    groups = [[w for w in g if w] for g in wanted]
    groups = [g for g in groups if g]
    if not groups:
        return None, []
    if doc is None:
        return None, []
    have = words_of(doc)
    found = []
    for g in groups:
        for phrase in g:
            parts = [_stem(p) for p in re.findall(r"[a-z]+", phrase.lower())]
            if parts and all(p in have for p in parts):
                found.append(phrase)
                break
    return len(found) / len(groups), found


class VlmCaptioner:
    def __init__(self, base_url: str, model: str, data_class: str, lab_hosts: tuple[str, ...] = (), timeout: float = 120.0):
        check_egress("openai_compatible", base_url, data_class, lab_hosts)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def describe(self, crop: np.ndarray) -> dict[str, Any]:
        import cv2
        import httpx

        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise CaptionError("could not encode the crop")
        body = {"model": self.model, "temperature": 0, "max_tokens": 140, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}},
            {"type": "text", "text": PROMPT}]}]}
        try:
            r = httpx.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout)
        except httpx.TransportError as e:
            raise CaptionError(f"{self.base_url} did not answer ({type(e).__name__})") from e
        if r.status_code >= 400:
            raise CaptionError(f"{self.base_url} returned {r.status_code}")
        return parse_caption(r.json()["choices"][0]["message"].get("content") or "")


def caption_pending(ctx: Any, captioner, load_crop: Callable[[dict[str, Any]], Optional[np.ndarray]], workers: int = 4,
                    limit: int = 100_000, say: Callable[[str], None] = lambda _m: None) -> dict[str, int]:
    """Describe every stored tracklet that has a thumbnail and no caption yet, a few at a time.

    The model server answers several requests at once, so ``workers`` requests run in parallel."""
    counts = {"tracklets": 0, "captioned": 0, "already": 0, "no_crop": 0, "failed": 0}
    docs = ctx.store.query("tracklet", limit=limit, newest_first=False)
    todo = []
    for d in docs:
        counts["tracklets"] += 1
        if not d.get("thumb_ref"):
            counts["no_crop"] += 1
        elif ctx.store.get(KIND, d["tracklet_id"]) is not None:
            counts["already"] += 1
        else:
            todo.append(d)
    ctx.log.append("captioning_started", "search", {"todo": len(todo), "model": getattr(captioner, "model", None)})
    t0 = time.time()

    def one(d: dict[str, Any]) -> str:
        img = load_crop(d)
        if img is None or img.size == 0:
            return "no_crop"
        try:
            cap = captioner.describe(img)
        except CaptionError as e:
            ctx.log.append("caption_failed", "search", {"tracklet_id": d["tracklet_id"], "error": str(e)})
            return "failed"
        doc = {"tracklet_id": d["tracklet_id"], "camera_id": d["camera_id"], "ts": float(d["start_ts"]), "global_id": d.get("global_id"),
               **cap, "model": getattr(captioner, "model", None), "producer": "model"}
        ctx.store.put(KIND, d["tracklet_id"], doc, camera_id=d["camera_id"], ts=float(d["start_ts"]), global_id=d.get("global_id"))
        return "captioned"

    with ThreadPoolExecutor(max(1, workers)) as ex:
        for i, outcome in enumerate(ex.map(one, todo), 1):
            counts[outcome] += 1
            if i % 200 == 0:
                say(f"{i} of {len(todo)} in {time.time() - t0:.0f} s: {counts}")
    ctx.log.append("captioning_finished", "search", dict(counts))
    return counts
