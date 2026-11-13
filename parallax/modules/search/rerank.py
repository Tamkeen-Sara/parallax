"""Second look at the top search results with the local vision model.

The first stage (text image matcher or colour attributes) ranks every tracklet cheaply. This stage
shows the best few thumbnails to the vision model together with the query and asks whether each
person fits the description. The answer is blended with the first stage score. Everything stays on
the lab network: the call goes through the same egress check as every other model call, and faces
in the thumbnail are masked before it leaves this process.
"""

from __future__ import annotations

import base64
from typing import Any, Optional

import numpy as np

from parallax.modules.search.image_query import mask_query_crop
from parallax.orchestrator.llm import check_egress

PROMPT = (
    "A security operator is looking for a person described as: \"{query}\".\n"
    "Look only at clothing, build, carried items and colours in the image. Do not guess who the person is.\n"
    "Does the person in the image fit the description? Answer with one word, yes, no or unsure, "
    "then a short reason on the same line."
)
SCORE = {"yes": 1.0, "unsure": 0.5, "no": 0.0}


class RerankError(RuntimeError):
    pass


def parse_answer(text: str) -> tuple[str, str]:
    """The verdict word and the reason. An answer that starts with none of the three counts as unsure."""
    clean = (text or "").strip().lower().lstrip("*_ \"'`")
    for word in ("yes", "no", "unsure"):
        if clean.startswith(word):
            return word, (text or "").strip()[len(word):].strip(" .:,-*_") or ""
    return "unsure", (text or "").strip()[:160]


class VlmReranker:
    def __init__(self, base_url: str, model: str, data_class: str, lab_hosts: tuple[str, ...] = (), timeout: float = 300.0, blend: float = 0.5):
        check_egress("openai_compatible", base_url, data_class, lab_hosts)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.blend = min(1.0, max(0.0, blend))

    def ask(self, query: str, crop: np.ndarray) -> tuple[str, str]:
        import cv2
        import httpx

        ok, buf = cv2.imencode(".jpg", mask_query_crop(crop), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RerankError("could not encode the thumbnail")
        b64 = base64.b64encode(buf.tobytes()).decode()
        body = {
            "model": self.model, "temperature": 0, "max_tokens": 60,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": PROMPT.format(query=query.replace('"', "'"))},
            ]}],
        }
        last: Optional[Exception] = None
        for _attempt in range(2):
            try:
                r = httpx.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout)
                break
            except httpx.TransportError as e:
                last = e
        else:
            raise RerankError(f"{self.base_url} did not answer ({type(last).__name__})")
        if r.status_code >= 400:
            raise RerankError(f"{self.base_url} returned {r.status_code}")
        return parse_answer(r.json()["choices"][0]["message"].get("content") or "")

    def rerank(self, query: str, rows: list[dict[str, Any]], load_crop, top: int) -> list[dict[str, Any]]:
        """Re-order the first ``top`` rows. ``load_crop(row)`` returns a BGR thumbnail or None.

        Rows without a thumbnail keep their first stage score and are marked as not checked. Rows
        after ``top`` are left as they are, below the checked ones.
        """
        head, tail = rows[:top], rows[top:]
        for r in head:
            crop = load_crop(r)
            if crop is None:
                r["vlm"] = {"verdict": "not_checked", "reason": "no thumbnail stored"}
                continue
            verdict, reason = self.ask(query, crop)
            r["vlm"] = {"verdict": verdict, "reason": reason, "model": self.model}
            r["first_stage_score"] = r["score"]
            r["score"] = round((1 - self.blend) * float(r["score"]) + self.blend * SCORE[verdict], 4)
            r.setdefault("matched", []).append(f"vision model: {verdict}")
        head.sort(key=lambda r: -r["score"])
        return head + tail
