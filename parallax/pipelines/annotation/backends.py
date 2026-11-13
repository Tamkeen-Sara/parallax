"""Model backends for proposers and judges.

Every backend answers one request: a step from the task spec (which model or rule, which prompt,
which parameters), the part of the Event Record the step may read, the allowed labels and, for
vision models, optional images. It returns a dict with ``label`` (or ``verdict`` for a judge),
``reason`` and ``confidence``.

* ``rule``: a named Python rule over the Event Record. Rules are transparent baselines and the
  programmatic judge; they also keep the test suite on CPU without network.
* ``transformers``: a local vision language model loaded in process with Hugging Face
  transformers. This runs on Kaggle GPUs for public data now and on the lab workstation later.
* ``openai_compatible``: a model served on the lab network (vLLM or Ollama). On campus records
  the endpoint must be on the lab network, checked by ``check_egress``.
* ``recorded``: answers produced earlier, for example by a Kaggle batch, read back by record id.

Two guards apply to every backend. Campus records are refused on Kaggle (``check_location``),
and campus records are refused by any endpoint outside the lab (``check_egress``).
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

from parallax.orchestrator.llm import check_egress
from parallax.pipelines.annotation.spec import ModelStep

PROMPT_DIR = Path("configs/annotation/prompts")


class BackendError(RuntimeError):
    pass


class CampusDataRefused(BackendError):
    """Raised when campus-derived data would be processed somewhere it must never go."""


def running_on_kaggle() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"))


def check_location(record: dict[str, Any]) -> None:
    """Campus data is processed only on the lab workstation, never on Kaggle."""
    if record.get("data_class") != "public" and running_on_kaggle():
        raise CampusDataRefused(
            f"record {record.get('record_id')} is {record.get('data_class')!r} data and this process runs on Kaggle; "
            "only public datasets may be processed there")


RuleFn = Callable[[dict[str, Any], dict[str, Any], list[str]], dict[str, Any]]
RULES: dict[str, RuleFn] = {}


def rule(name: str) -> Callable[[RuleFn], RuleFn]:
    """Register a rule under a name that task specs can refer to."""
    def deco(fn: RuleFn) -> RuleFn:
        RULES[name] = fn
        return fn
    return deco


MAX_LIST = 30


def _shorten(node: Any) -> Any:
    """Keep prompts short: a list longer than ``MAX_LIST`` (a crowded clip has dozens of tracks) is cut and says so."""
    if isinstance(node, list):
        out = [_shorten(x) for x in node[:MAX_LIST]]
        return out + [f"... {len(node) - MAX_LIST} more not shown"] if len(node) > MAX_LIST else out
    if isinstance(node, dict):
        return {k: _shorten(v) for k, v in node.items()}
    return node


def render_prompt(step: ModelStep, view: dict[str, Any], labels: list[str], prompt_dir: Path = PROMPT_DIR) -> str:
    """Fill a prompt template with the record view, the allowed labels and the step's parameters."""
    p = Path(step.prompt)
    if not p.is_absolute() and not p.exists():
        p = prompt_dir / step.prompt
    text = p.read_text(encoding="utf-8")
    for key, value in step.params.items():
        text = text.replace("{" + key + "}", str(value))
    return text.replace("{record}", json.dumps(_shorten(view), separators=(",", ":"), sort_keys=True, default=str)).replace("{labels}", ", ".join(labels))


def parse_reply(text: str, key: str, labels: list[str]) -> dict[str, Any]:
    """Pull the JSON object out of a model reply and check its label against the allowed ones.

    Models wrap JSON in prose or code fences, so the last balanced object in the text is used.
    A reply that names no allowed label becomes ``unsure`` with confidence 0, never a guess. An
    empty ``labels`` list means free text, as for search descriptions.
    """
    candidates = re.findall(r"\{[^{}]*\}", text, flags=re.S)
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        value = str(obj.get(key, "")).strip()
        if value and (value in labels or not labels):
            try:
                conf = float(obj.get("confidence", 0.5))
            except (TypeError, ValueError):
                conf = 0.5
            return {key: value, "reason": str(obj.get("reason", "")).strip()[:500], "confidence": max(0.0, min(1.0, conf))}
    return {key: "unsure", "reason": f"the reply named none of {labels}: {text[:200]!r}", "confidence": 0.0}


class Backend:
    name = "base"

    def run(self, step: ModelStep, view: dict[str, Any], record: dict[str, Any], labels: list[str],
            role: str = "proposer", images: Optional[list[Any]] = None, task: str = "") -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


class RuleBackend(Backend):
    name = "rule"

    def run(self, step, view, record, labels, role="proposer", images=None, task=""):
        check_location(record)
        if step.rule not in RULES:
            raise BackendError(f"no rule named {step.rule!r}; registered rules are {sorted(RULES)}")
        out = RULES[step.rule](view, step.params, labels)
        key = "label" if role == "proposer" else "verdict"
        if key not in out:
            raise BackendError(f"rule {step.rule} returned no {key!r}")
        return {"confidence": 1.0, "reason": "", **out}


class RecordedBackend(Backend):
    """Answers recorded earlier, keyed by (task, record_id, role)."""

    name = "recorded"

    def __init__(self, answers: dict[tuple[str, str, str], dict[str, Any]]):
        self.answers = answers

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "RecordedBackend":
        answers = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                answers[(r["task"], r["record_id"], r["role"])] = r["output"]
        return cls(answers)

    def run(self, step, view, record, labels, role="proposer", images=None, task=""):
        key = (task, record["record_id"], role)
        if key not in self.answers:
            raise BackendError(f"no recorded {role} answer for task {key[0]!r} and record {key[1]}")
        return self.answers[key]


class OpenAICompatBackend(Backend):
    """A model on an OpenAI-compatible server, normally vLLM on the lab workstation."""

    name = "openai_compatible"

    def __init__(self, base_url: str, lab_hosts: tuple[str, ...] = (), timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.lab_hosts = lab_hosts
        self.timeout = timeout

    def run(self, step, view, record, labels, role="proposer", images=None, task=""):
        import httpx

        check_location(record)
        check_egress("openai_compatible", self.base_url, record.get("data_class", "campus"), self.lab_hosts)
        content: list[dict[str, Any]] = [{"type": "text", "text": render_prompt(step, view, labels)}]
        for img in images or []:
            content.insert(0, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg_b64(img)}})
        body = {"model": step.model, "temperature": 0, "max_tokens": int(step.params.get("max_tokens", 300)),
                "messages": [{"role": "user", "content": content}]}
        # A CPU served model can be slow when the machine is busy, so a timeout is tried again before it counts as a failure.
        last: Optional[Exception] = None
        for _attempt in range(3):
            try:
                r = httpx.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout)
                break
            except httpx.TransportError as e:
                last = e
        else:
            raise BackendError(f"{self.base_url} did not answer after 3 tries ({type(last).__name__})")
        if r.status_code >= 400:
            raise BackendError(f"{self.base_url} returned {r.status_code}: {r.text[:200]}")
        text = r.json()["choices"][0]["message"].get("content") or ""
        return parse_reply(text, "label" if role == "proposer" else "verdict", labels)


class TransformersBackend(Backend):
    """A vision language model loaded in this process with Hugging Face transformers.

    Used on Kaggle GPUs for public data and on the workstation for campus data. The model is
    loaded once per name. Generation is greedy, so a rerun gives the same answer.
    """

    name = "transformers"

    def __init__(self, device: str = "cuda", dtype: str = "float16"):
        self.device = device
        self.dtype = dtype
        self._models: dict[str, tuple[Any, Any]] = {}

    def _load(self, name: str) -> tuple[Any, Any]:
        if name not in self._models:
            import gc

            import torch

            # One model at a time: two 4B models in fp16 do not fit on one 15 GB GPU together.
            self._models.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            from transformers import AutoModelForImageTextToText, AutoProcessor

            proc = AutoProcessor.from_pretrained(name, trust_remote_code=False)
            model = AutoModelForImageTextToText.from_pretrained(
                name, torch_dtype=getattr(torch, self.dtype), device_map="auto" if self.device == "cuda" else None)
            model.eval()
            self._models[name] = (proc, model)
        return self._models[name]

    def complete(self, model_name: str, prompt: str, images: Optional[list[Any]] = None, max_tokens: int = 300) -> str:
        """Greedy generation for one prompt and its images, returning the raw reply text.

        Images are limited to ``MAX_SIDE`` pixels on the longest side. If the GPU still runs out of
        memory the images are halved and the request is retried once, then the error is raised.
        """
        import gc

        import torch

        proc, model = self._load(model_name)
        imgs = [_limit(i, MAX_SIDE) for i in images or []]
        for attempt in (0, 1):
            try:
                content: list[dict[str, Any]] = [{"type": "image", "image": _to_pil(img)} for img in imgs]
                content.append({"type": "text", "text": prompt})
                inputs = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                                  tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=int(max_tokens), do_sample=False)
                return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            except torch.OutOfMemoryError:
                inputs = out = None
                gc.collect()
                torch.cuda.empty_cache()
                if attempt:
                    raise
                imgs = [_limit(i, max(64, int(max(i.shape[:2]) * 0.5))) for i in imgs]
        raise AssertionError("unreachable")

    def run(self, step, view, record, labels, role="proposer", images=None, task=""):
        check_location(record)
        text = self.complete(step.model, render_prompt(step, view, labels), images, int(step.params.get("max_tokens", 300)))
        return parse_reply(text, "label" if role == "proposer" else "verdict", labels)


MAX_SIDE = 448


def _limit(img: Any, side: int) -> Any:
    import cv2

    h, w = img.shape[:2]
    if max(h, w) <= side:
        return img
    k = side / max(h, w)
    return cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)


def _jpeg_b64(img: Any) -> str:
    import cv2

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise BackendError("could not encode an image")
    return base64.b64encode(buf.tobytes()).decode()


def _to_pil(img: Any) -> Any:
    from PIL import Image
    import cv2

    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def make_backend(step: ModelStep, recorded: Optional[RecordedBackend] = None, base_url: Optional[str] = None,
                 lab_hosts: tuple[str, ...] = (), device: str = "cuda") -> Backend:
    if step.backend == "rule":
        return RuleBackend()
    if step.backend == "recorded":
        if recorded is None:
            raise BackendError("a recorded step needs recorded answers (pass --answers)")
        return recorded
    if step.backend == "openai_compatible":
        if not base_url:
            raise BackendError("an openai_compatible step needs a base_url on the lab network")
        return OpenAICompatBackend(base_url, lab_hosts)
    if step.backend == "transformers":
        return TransformersBackend(device)
    raise BackendError(f"unknown backend {step.backend!r}")
