"""Model clients for the reasoning agent.

Every client answers one stateless request: a system prompt, one user message holding the full
case state as text, and the tool schemas. The reply is a list of tool calls. Concluding is itself
a tool (``conclude``), so the final verdict arrives as structured arguments on every provider.

Clients:
- ``OpenAICompatClient``: any OpenAI-compatible chat completions endpoint. The settled decision
  (28 October 2026) is a Qwen3 model served on the lab workstation through vLLM or Ollama.
- ``AnthropicClient`` and ``GroqClient``: hosted APIs, kept only as an optional experiment on
  public data. ``build_client`` refuses them for any site whose ``data_class`` is ``campus``.
- ``ScriptedPlanner``: a deterministic offline planner for tests and for demos without any model.
  It is not the reasoning agent and every case it handles is labelled as scripted.
- ``ReplayClient``: returns responses recorded in the event log, for exact replay.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

import httpx


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    calls: list[ToolCall]
    text: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    raw: Any = None
    latency_ms: float = 0.0

    def to_record(self) -> dict[str, Any]:
        return {
            "calls": [{"name": c.name, "arguments": c.arguments} for c in self.calls],
            "text": self.text,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }

    @staticmethod
    def from_record(rec: dict[str, Any]) -> "LLMResponse":
        return LLMResponse(
            calls=[ToolCall(c["name"], c.get("arguments", {})) for c in rec.get("calls", [])],
            text=rec.get("text", ""),
            model=rec.get("model", ""),
            input_tokens=int(rec.get("input_tokens", 0)),
            output_tokens=int(rec.get("output_tokens", 0)),
        )


class LLMError(RuntimeError):
    pass


class LLMClient:
    name = "base"
    model = ""

    def complete(self, system: str, user: str, tools: list[dict[str, Any]], state: Optional[dict[str, Any]] = None) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError


class AnthropicClient(LLMClient):
    name = "anthropic"

    def __init__(self, model: str, api_key_env: str = "ANTHROPIC_API_KEY", base_url: Optional[str] = None, timeout: float = 60.0):
        self.model = model
        self.key = os.environ.get(api_key_env)
        if not self.key:
            raise LLMError(f"environment variable {api_key_env} is not set")
        self.url = (base_url or "https://api.anthropic.com") + "/v1/messages"
        self.timeout = timeout

    def complete(self, system: str, user: str, tools: list[dict[str, Any]], state=None) -> LLMResponse:
        body = {
            "model": self.model,
            "max_tokens": 1500,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools],
            "tool_choice": {"type": "any"},
        }
        t0 = time.perf_counter()
        r = httpx.post(self.url, json=body, timeout=self.timeout, headers={"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        if r.status_code >= 400:
            raise LLMError(f"Anthropic API {r.status_code}: {r.text[:300]}")
        data = r.json()
        calls, text = [], []
        for block in data.get("content", []):
            if block.get("type") == "tool_use":
                calls.append(ToolCall(block["name"], block.get("input", {})))
            elif block.get("type") == "text":
                text.append(block.get("text", ""))
        u = data.get("usage", {})
        return LLMResponse(calls, "\n".join(text), data.get("model", self.model), u.get("input_tokens", 0), u.get("output_tokens", 0), data, (time.perf_counter() - t0) * 1000)


THINK = re.compile(r"<think>.*?(</think>|$)", re.S)
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def text_tool_calls(text: str) -> list[ToolCall]:
    """Tool calls written as ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` in a reply."""
    calls = []
    for m in TOOL_CALL.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", obj.get("parameters", {}))
            calls.append(ToolCall(str(obj["name"]), args if isinstance(args, dict) else {"_unparsed": args}))
    return calls


class OpenAICompatClient(LLMClient):
    name = "openai_compatible"

    # After a refused connection the local server is treated as down for this long, so each case
    # falls back at once instead of waiting seconds on the same failed connection every time.
    down_cooldown_s = 300.0

    def __init__(self, model: str, base_url: str, api_key_env: Optional[str] = None, timeout: float = 90.0, max_tokens: int = 4096):
        self.model = model
        # A reasoning model thinks before it calls a tool, so the answer needs room for both.
        self.max_tokens = max_tokens
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = os.environ.get(api_key_env or "", "") if api_key_env else os.environ.get("OPENAI_API_KEY", "none")
        self.timeout = timeout
        self._down_until = 0.0

    def complete(self, system: str, user: str, tools: list[dict[str, Any]], state=None) -> LLMResponse:
        if time.monotonic() < self._down_until:
            raise LLMError(f"{self.url} refused a connection recently; not retrying for {self.down_cooldown_s:.0f} s")
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "tools": [{"type": "function", "function": t} for t in tools],
            # "auto", not "required": vLLM turns "required" into constrained JSON, which a thinking model
            # breaks by opening with <think>, and every call then fails with HTTP 400.
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        t0 = time.perf_counter()
        try:
            r = httpx.post(self.url, json=body, timeout=self.timeout, headers={"Authorization": f"Bearer {self.key}"})
        except httpx.ConnectError as e:
            self._down_until = time.monotonic() + self.down_cooldown_s
            raise LLMError(f"cannot reach {self.url}: {e}") from e
        except httpx.HTTPError as e:
            raise LLMError(f"cannot reach {self.url}: {e}") from e
        if r.status_code >= 400:
            err = LLMError(f"{self.url} returned {r.status_code}: {r.text[:300]}")
            err.status = r.status_code  # type: ignore[attr-defined]
            try:
                err.retry_after = float(r.headers.get("retry-after") or 0) or None  # type: ignore[attr-defined]
            except ValueError:
                err.retry_after = None  # type: ignore[attr-defined]
            raise err
        data = r.json()
        msg = data["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments") or "{}"
            try:
                parsed = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                parsed = {"_unparsed": args}
            calls.append(ToolCall(fn.get("name", ""), parsed))
        text = THINK.sub("", msg.get("content") or "").strip()
        if not calls:
            # A server without a tool parser returns the calls as Hermes tags in the text.
            calls = text_tool_calls(text)
        u = data.get("usage", {})
        return LLMResponse(calls, text, data.get("model", self.model), u.get("prompt_tokens", 0), u.get("completion_tokens", 0), data, (time.perf_counter() - t0) * 1000)


class KeyPool:
    """Several API keys used in turn, each resting after the provider rate-limits it.

    Keys come from one environment variable holding a comma-separated list (``GROQ_API_KEYS``)
    and from numbered variables (``GROQ_API_KEY``, ``GROQ_API_KEY_1``, ``GROQ_API_KEY_2`` ...),
    so free-tier keys can be added without changing any configuration. Requests rotate through
    the keys to spread the load. A key that gets HTTP 429 rests for the time the provider asks
    (``retry-after``), or a minute; one that gets 401 or 403 is dropped for the run. Only key
    positions ever reach the log, never the keys.
    """

    def __init__(self, env: str):
        keys: list[str] = []
        for part in os.environ.get(env + "S", "").split(","):
            if part.strip():
                keys.append(part.strip())
        for name in [env] + [f"{env}_{i}" for i in range(1, 51)]:
            v = os.environ.get(name, "").strip()
            if v and v not in keys:
                keys.append(v)
        if not keys:
            raise LLMError(f"no API keys found; set {env}S to a comma-separated list, or {env} and {env}_1, {env}_2 ...")
        self.keys = keys
        self.rest_until = [0.0] * len(keys)
        self.dead = [False] * len(keys)
        self.next = 0

    def take(self) -> Optional[int]:
        """Index of the next usable key, or None when every key is resting or dropped."""
        now = time.monotonic()
        for k in range(len(self.keys)):
            i = (self.next + k) % len(self.keys)
            if not self.dead[i] and self.rest_until[i] <= now:
                self.next = (i + 1) % len(self.keys)
                return i
        return None

    def rest(self, i: int, seconds: float) -> None:
        self.rest_until[i] = time.monotonic() + seconds

    def drop(self, i: int) -> None:
        self.dead[i] = True


class GroqClient(OpenAICompatClient):
    """Groq's OpenAI-compatible endpoint with a rotating pool of free-tier keys.

    A rate-limited key does not fail the request: the next key is tried at once. Only when every
    key is resting or rejected does the client raise, and the orchestrator then falls back to
    the next provider in its chain. Free-tier usage is billed at nothing, so the case cost stays
    at the configured per-token rates (set them to 0 for the free tier).
    """

    name = "groq"
    BASE_URL = "https://api.groq.com/openai/v1"

    def __init__(self, model: str, base_url: Optional[str] = None, api_key_env: Optional[str] = None, timeout: float = 60.0):
        super().__init__(model, base_url or self.BASE_URL, None, timeout)
        self.pool = KeyPool(api_key_env or "GROQ_API_KEY")
        self.last_key_index: Optional[int] = None

    # When every key is resting, wait this long at most for the first one to recover before giving
    # up. Free-tier limits reset within seconds to a minute, and a background case can afford it.
    max_wait_s = 45.0

    def complete(self, system: str, user: str, tools: list[dict[str, Any]], state=None) -> LLMResponse:
        reasons = []
        waited = 0.0
        for _ in range(4 * len(self.pool.keys)):
            i = self.pool.take()
            if i is None:
                live = [t for t, d in zip(self.pool.rest_until, self.pool.dead) if not d]
                pause = (min(live) - time.monotonic()) if live else None
                if pause is None or waited + pause > self.max_wait_s:
                    break
                time.sleep(max(0.0, pause) + 0.1)
                waited += max(0.0, pause) + 0.1
                continue
            self.key, self.last_key_index = self.pool.keys[i], i
            try:
                return super().complete(system, user, tools, state)
            except LLMError as e:
                status = getattr(e, "status", None)
                # Groq answers 400 "Organization has been restricted" for a suspended account's key.
                restricted = status == 400 and "restricted" in str(e).lower()
                if status in (401, 403) or restricted:
                    self.pool.drop(i)
                    reasons.append(f"key {i + 1} rejected")
                    continue
                if status == 429:
                    self.pool.rest(i, getattr(e, "retry_after", None) or 60.0)
                    reasons.append(f"key {i + 1} rate-limited")
                    continue
                raise
        raise LLMError(f"all {len(self.pool.keys)} Groq keys are resting or rejected ({'; '.join(reasons) or 'none available'})")


class ReplayClient(LLMClient):
    name = "replay"

    def __init__(self, recorded: list[dict[str, Any]]):
        self.recorded = list(recorded)
        self.i = 0
        self.model = recorded[0].get("model", "replay") if recorded else "replay"

    def complete(self, system: str, user: str, tools: list[dict[str, Any]], state=None) -> LLMResponse:
        if self.i >= len(self.recorded):
            raise LLMError("replay ran past the recorded responses")
        rec = self.recorded[self.i]
        self.i += 1
        return LLMResponse.from_record(rec)


class ScriptedPlanner(LLMClient):
    """Deterministic offline planner. It follows the written playbooks literally and cites only
    claims that are already verified. It exists so the platform demonstrates the full loop,
    guardrails, evidence board and replay without a model; it is labelled on every case."""

    name = "scripted"
    model = "scripted-offline-planner"

    def complete(self, system: str, user: str, tools: list[dict[str, Any]], state: Optional[dict[str, Any]] = None) -> LLMResponse:
        st = state or {}
        done = {(c["name"], json.dumps(c["arguments"], sort_keys=True)) for c in st.get("history", [])}
        names = {t["name"] for t in tools}

        def todo(name: str, **args) -> Optional[ToolCall]:
            if name not in names:
                return None
            key = (name, json.dumps(args, sort_keys=True))
            return None if key in done else ToolCall(name, args)

        ev = st.get("event")
        board = st.get("claims", [])
        plan: list[Optional[ToolCall]] = []
        if ev:
            eid = ev["event_id"]
            plan.append(todo("get_event", event_id=eid))
            plan.append(todo("m1_what_is_it", event_id=eid))
            for tid in ev.get("tracklet_ids", [])[:2]:
                plan.append(todo("m2_who_is_it", tracklet_id=tid))
            for gid in st.get("identities", [])[:2]:
                plan.append(todo("m2_where_else", global_id=gid, ts_from=ev["ts_start"] - 3600, ts_to=ev["ts_end"] + 3600))
            plan.append(todo("m2_who_was_near", camera_id=ev["camera_id"], ts=ev["ts_end"], seconds=20))
            plan.append(todo("look_at_frames", target=eid, question=f"Is there a {ev['kind'].replace('_', ' ')} in this frame?", expected=ev["kind"]))
            plan.append(todo("m1_how_urgent", event_id=eid))
        else:
            q = (st.get("question") or "").lower()
            gids = re.findall(r"\bp\d+\b", q)
            if gids:
                for g in gids[:2]:
                    plan.append(todo("m2_where_else", global_id=g.upper()))
            for g in st.get("identities", [])[:2]:
                plan.append(todo("m2_where_else", global_id=g))
            if any(w in q for w in ("shirt", "wearing", "trousers", "kameez", "shalwar", "jacket", "dress", "colour", "color", "red", "blue", "white", "black", "green", "yellow")):
                plan.append(todo("m3_find_person", description=st.get("question", "")))
            cams = re.findall(r"\b(?:camera|cam)\s*0?(\d+)", q)
            if "bag" in q or "left" in q:
                for e in st.get("recent_events", [])[:1]:
                    plan.append(todo("get_event", event_id=e))
            if cams and not gids and not plan:
                plan.append(todo("activity_who_passed", camera_id=f"cam{int(cams[0]):02d}", ts_from=0, ts_to=4e9))
        nxt = [c for c in plan if c is not None]
        if nxt and st.get("round", 0) < 6:
            return LLMResponse(nxt[:3], "", self.model)
        verified = [c for c in board if c["status"] == "verified"]
        sentences = []
        for c in verified[:5]:
            sentences.append({"text": c["text"], "claim_ids": [c["claim_id"]]})
        if ev:
            kind_ok = any(c["topic"].startswith(f"event_kind:{ev['event_id']}=") and c["status"] == "verified" and c["topic"].endswith(ev["kind"]) for c in board)
            flag_ok = any(c["topic"].startswith(f"event_flag:{ev['event_id']}") and c["status"] == "verified" for c in board)
            if kind_ok or (flag_ok and ev.get("status") == "confirmed"):
                verdict = "abnormal"
            elif flag_ok and ev["kind"] == "abandoned_object":
                owner_left = any(c["topic"].startswith("trajectory:") and c["status"] == "verified" for c in board)
                verdict = "abnormal" if owner_left else "insufficient"
            else:
                verdict = "insufficient"
            sev = next((c["topic"].split("=")[-1] for c in board if c["topic"].startswith(f"urgency:{ev['event_id']}")), ev.get("severity", "medium"))
            args = {"verdict": verdict, "severity": sev, "explanation": sentences}
        else:
            args = {"verdict": "answer" if sentences else "insufficient", "explanation": sentences}
        return LLMResponse([ToolCall("conclude", args)], "", self.model)


HOSTED_PROVIDERS = frozenset({"anthropic", "groq"})
DATA_CLASSES = ("campus", "public")


class EgressRefused(LLMError):
    """Raised when a client would send campus-derived text to a host outside the lab network."""


def is_lab_url(url: Optional[str], lab_hosts: tuple[str, ...] | list[str] = ()) -> bool:
    """True when ``url`` points at a host on the lab network.

    Loopback and private addresses count as lab hosts, as do names ending in ``.local`` or
    ``.lan`` and any host listed in ``agent.lab_hosts``. Everything else is treated as external.
    """
    host = (urlparse(url or "").hostname or "").lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".local") or host.endswith(".lan"):
        return True
    if host in {h.lower() for h in lab_hosts}:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback


def check_egress(provider: str, base_url: Optional[str], data_class: str, lab_hosts: tuple[str, ...] | list[str] = ()) -> None:
    """Refuse any client that would carry campus-derived text off the lab network.

    Campus footage and everything derived from it, including case text, stays inside the lab.
    Hosted providers are allowed only for sites whose ``data_class`` is ``public``, as an
    optional experiment on public datasets. A local OpenAI-compatible server is allowed for
    campus data only when its address is on the lab network.
    """
    if data_class not in DATA_CLASSES:
        raise EgressRefused(f"unknown data_class {data_class!r}; expected one of {DATA_CLASSES}")
    if data_class == "public" or provider in ("scripted", "replay"):
        return
    if provider in HOSTED_PROVIDERS:
        raise EgressRefused(
            f"provider {provider} is a hosted API and this site holds campus data; campus-derived text never "
            "leaves the lab. Use provider openai_compatible with a server on the lab network."
        )
    if provider == "openai_compatible" and not is_lab_url(base_url, lab_hosts):
        raise EgressRefused(
            f"{base_url} is not on the lab network and this site holds campus data. Point base_url at a lab "
            "server, or list its host name in agent.lab_hosts if it is inside the lab."
        )


def build_client(provider: str, model: str, base_url: Optional[str], api_key_env: Optional[str],
                 data_class: str = "public", lab_hosts: tuple[str, ...] | list[str] = (), timeout: Optional[float] = None) -> LLMClient:
    """Create the client for ``provider`` after the egress check for this site's data class."""
    check_egress(provider, base_url, data_class, lab_hosts)
    if provider == "anthropic":
        return AnthropicClient(model, api_key_env or "ANTHROPIC_API_KEY", base_url)
    if provider == "openai_compatible":
        if not base_url:
            raise LLMError("openai_compatible needs base_url")
        return OpenAICompatClient(model, base_url, api_key_env, **({"timeout": timeout} if timeout else {}))
    if provider == "groq":
        return GroqClient(model, base_url, api_key_env)
    if provider == "scripted":
        return ScriptedPlanner()
    raise LLMError(f"unknown provider {provider}")
