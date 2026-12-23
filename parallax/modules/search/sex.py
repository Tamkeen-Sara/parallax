"""Sex words in a search query, and the checks that make "a woman in white" return women.

A query may name the sex of the person wanted (team decision DEC-11, v0.6). Two signals can
check it:

- The "Female" output of the ``search/attributes`` bundle. Its threshold is the untuned PA-100K
  default, not one checked on a labelled split the way the attire thresholds are (DEC-11), so the
  gate only drops a person when the probability is clearly on the other side of the threshold by
  a margin; a person near the threshold stays in the results.
- The local vision model, asked "man or woman" about a result's thumbnail. It runs only on the
  best few results when ``search.vlm_rerank`` is on, and a person it calls the other sex is
  dropped; "unsure" keeps the person.

Neither signal identifies anyone. The answer is about the person described in the query, and
nothing here infers emotion or intent.
"""

from __future__ import annotations

import base64
import re
from typing import Any, Optional

import numpy as np

WOMAN_WORDS = ("woman", "women", "girl", "girls", "female", "females", "lady", "ladies")
MAN_WORDS = ("man", "men", "boy", "boys", "male", "males", "gentleman", "gentlemen", "guy", "guys")

PROMPT = (
    "The image is one person cut from a CCTV frame. Is this person a man or a woman? "
    "Answer with one word: man, woman or unsure."
)


def query_sex(text: str) -> Optional[str]:
    """"female" or "male" when the query names exactly one sex, None otherwise."""
    low = text.lower()
    woman = any(re.search(rf"\b{w}\b", low) for w in WOMAN_WORDS)
    man = any(re.search(rf"\b{w}\b", low) for w in MAN_WORDS)
    if woman == man:
        return None
    return "female" if woman else "male"


def person_female(docs: list[dict[str, Any]]) -> Optional[float]:
    """Mean "Female" probability over the tracklets of one row (its best sighting and the ones
    grouped under it), or None when none of them was scored by the attributes bundle."""
    vals = [float(((d.get("attributes") or {}).get("pedestrian") or {})["Female"]) for d in docs
            if "Female" in (((d.get("attributes") or {}).get("pedestrian")) or {})]
    return float(np.mean(vals)) if vals else None


def sex_gate(p_female: Optional[float], want: str, threshold: float, margin: float) -> str:
    """"keep", "drop" or "unknown" for one person, given the wanted sex.

    A person is dropped only when the probability is beyond the threshold by ``margin`` on the
    wrong side; without a probability the person is kept as unknown.
    """
    if p_female is None:
        return "unknown"
    if want == "female":
        return "drop" if p_female < threshold - margin else "keep"
    return "drop" if p_female >= threshold + margin else "keep"


def parse_sex(text: str) -> str:
    """The model's answer as female, male or unsure."""
    low = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip().lower().lstrip("*_ \"'`")
    if low.startswith(("woman", "female", "girl", "lady")):
        return "female"
    if low.startswith(("man", "male", "boy")):
        return "male"
    return "unsure"


class SexCheck:
    """One question to the local vision model about a crop. The host is checked with
    ``check_egress`` first, so on a campus site no crop leaves the lab network."""

    def __init__(self, base_url: str, model: str, data_class: str, lab_hosts: tuple[str, ...] = (), timeout: float = 60.0):
        from parallax.orchestrator.llm import check_egress

        check_egress("openai_compatible", base_url, data_class, lab_hosts)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def ask(self, crop: np.ndarray) -> str:
        import cv2
        import httpx

        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return "unsure"
        body = {
            "model": self.model, "temperature": 0, "max_tokens": 10,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}},
                {"type": "text", "text": PROMPT},
            ]}],
        }
        r = httpx.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        return parse_sex(r.json()["choices"][0]["message"].get("content") or "")
