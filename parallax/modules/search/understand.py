"""What a search query asks for, read by the local reasoning model instead of a fixed word list.

A word list cannot keep up with how people describe someone: "a lady in a white shawl", "girl with a
cat", "two students", "aunty at the gate", "a guy holding a box". The local reasoning model (Qwen3 on
the lab machine, ``agent.base_url``) reads the query once and returns, in a fixed JSON form, the sex
the query asks for (or "any" when it names a person, people or students without a sex), the colours,
the garments, and the things the person holds or carries with their synonyms. The query is text an
operator typed, not anything taken from footage, and ``check_egress`` still keeps the call on the
lab network for a campus site.

When the model is off or does not answer in time, search falls back to the word rules in
``parse_query`` and ``sex.query_sex`` and says so in its answer, so a search never fails because
the model is busy.
"""

from __future__ import annotations

import json
import re
import threading
from typing import Any, Optional

from parallax.orchestrator.llm import check_egress

PROMPT = (
    "You turn a CCTV person search query into JSON. Reply with one line of JSON only, no other text.\n"
    'Fields: "sex": "female" if the query asks for a woman, girl, lady or any female person, "male" if it asks for a man, boy '
    'or any male person, "any" otherwise (a person, people, someone, student, teacher, child with no sex named); '
    '"upper_colours", "lower_colours", "any_colours": lists of colour words (upper body, lower body, or not said); '
    '"garments": list of clothing words; '
    '"things": list of the objects or animals the person holds, carries, uses or is with, each as a list of the word '
    'and up to three synonyms or close words, for example [["cat", "kitten"], ["umbrella"]]; '
    '"actions": list of what the person is doing, such as walking, sitting, running, standing, using a phone.\n'
    "Clothing and bags that are worn go in garments, not things, except a bag held in the hand.\n"
    "Query: {query}"
)

# Words the model puts in a field when the query says nothing about it.
FILLERS = {"any", "none", "unknown", "n/a", "null", "clothing", "clothes"}

_cache: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


class UnderstandError(RuntimeError):
    """The reasoning model could not be reached or gave no usable reading."""


def parse_reading(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise UnderstandError("the answer held no JSON object")
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise UnderstandError(f"the answer was not valid JSON ({e.msg})") from e

    def words(key: str) -> list[str]:
        v = raw.get(key) or []
        out = [str(x).strip().lower() for x in (v if isinstance(v, list) else [v]) if str(x).strip()]
        return [w for w in out if w not in FILLERS]

    things = []
    raw_things = raw.get("things") or []
    if isinstance(raw_things, str):
        raw_things = [raw_things]
    for g in raw_things:
        group = [str(w).strip().lower() for w in (g if isinstance(g, list) else [g]) if str(w).strip() and str(w).strip().lower() not in FILLERS]
        if group:
            things.append(group[:4])
    sex = str(raw.get("sex", "any")).strip().lower()
    return {"sex": sex if sex in ("female", "male") else None, "upper": words("upper_colours"), "lower": words("lower_colours"),
            "any": words("any_colours"), "garments": words("garments"), "things": things, "actions": words("actions")}


def read_query(query: str, base_url: Optional[str], model: str, data_class: str, lab_hosts: tuple[str, ...] = (),
               timeout: float = 20.0) -> dict[str, Any]:
    """The model's reading of a query, cached per query text."""
    key = query.strip().lower()
    with _lock:
        if key in _cache:
            return _cache[key]
    if not base_url:
        raise UnderstandError("agent.base_url is not set")
    check_egress("openai_compatible", base_url, data_class, lab_hosts)
    import httpx

    body = {"model": model, "temperature": 0, "max_tokens": 300,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": PROMPT.format(query=query.replace("\n", " ")) + " /no_think"}]}
    try:
        r = httpx.post(base_url.rstrip("/") + "/chat/completions", json=body, timeout=timeout)
    except httpx.TransportError as e:
        raise UnderstandError(f"{base_url} did not answer ({type(e).__name__})") from e
    if r.status_code >= 400:
        raise UnderstandError(f"{base_url} returned {r.status_code}")
    reading = parse_reading(r.json()["choices"][0]["message"].get("content") or "")
    with _lock:
        if len(_cache) > 2000:
            _cache.clear()
        _cache[key] = reading
    return reading
