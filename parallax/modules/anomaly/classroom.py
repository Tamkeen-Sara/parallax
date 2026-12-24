"""Classroom anomaly kinds of Module 1: crowding and phone use in class.

Both follow the cascade of the other kinds. Tier 1 is a cheap rule computed on every frame from
what perception already produced (person boxes, detector scores and pose keypoints); Tier 2 is a
second look at the flagged moment only.

Crowding
    Tier 1 counts the people in view on a camera. It flags when the count stays above the camera's
    limit for ``crowding_sustain_seconds``. The limit is the camera's configured capacity, or, when
    none is set, a multiple of the camera's running median count over its occupied frames (never
    below ``crowding_min_people``, and only after a warm-up, so the first class of the day is not
    a surge over an empty room). Tier 2 recounts the window's frames strictly: only boxes with a
    detector score of at least ``crowding_min_score``, after removing a box that lies almost wholly
    inside a larger one (the duplicate a tiled detector can leave behind). It confirms when the
    median strict count still reaches the limit, clears it below 80 percent of the limit, and
    escalates in between.

Phone use
    Tier 1 reads the pose of each person during a timetabled class: the head bowed with both hands
    together in front of the chest, or one hand held at the face. It flags when that pose covers
    most of the last ``phone_sustain_seconds``. Tier 2 asks the local vision model whether the
    person's crop shows a phone in the hand. When the model cannot answer in time, Tier 2 decides
    from a stricter pose share instead and says so in the event.

Nothing here infers emotion or intent: both kinds describe what is visible (how many people, a
phone in a hand). Severity and the alert rules that use these kinds are set per site.
"""

from __future__ import annotations

import base64
import json
import re
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Optional

import numpy as np

NOSE, LSH, RSH, LWR, RWR, LHIP, RHIP = 0, 5, 6, 9, 10, 11, 12
CONF = 0.3

# The second look's question. The first wording ("Is the person holding or using a mobile phone?")
# made Qwen3-VL-2B answer yes to 19 of 40 sampled campus phone events, nearly all of them a chin
# or mouth resting on a hand, so the question now names the poses that are not a phone.
# The question both phone looks ask, about a crop of one person with everything around them greyed
# out (``person_only``). A neighbour's phone in a padded crop, and a chin resting on a hand, made
# earlier wordings answer yes for almost anyone. A plain "is this student using a phone" still said
# yes to students whose hands were hidden behind a desk, so the model must now say whether the hands
# can be seen and whether it can see the phone itself. On small local samples checked by eye on site
# campus_gpu this wording said yes to both clear phone holders, to none of 25 students writing and to
# one of seven earlier false alerts (a sliver at the frame edge, which ``phone_box_ok`` now skips).
PHONE_PROMPT = (
    "The image shows one student from a classroom CCTV frame; everything outside the student is greyed out. "
    "First say whether the student's hands can be seen. Then say whether a mobile phone itself can be seen in the student's hand, "
    "at their ear or in their lap. Only answer yes if you can point to the phone; if the hands are hidden by a desk, a person or the "
    "edge of the image, answer no. Writing with a pen or resting the chin on a hand is not a phone. Reply with one line of JSON only: "
    '{"hands_visible": "yes" or "no", "phone_seen": "yes" or "no", "where": "hand", "ear", "lap" or "none"}.'
)
# A person box smaller than this, in frame pixels, is too small to show a phone, and a box cut by the
# left or right edge of the frame shows only part of the person; neither is asked about.
PHONE_MIN_W, PHONE_MIN_H, PHONE_EDGE_PX = 40, 80, 4
# Share of the box width and height added around a person, so the model sees the hands and desk.
PAD = 0.25


def _pt(k: np.ndarray, j: int) -> Optional[np.ndarray]:
    if k is None or j >= len(k) or not np.isfinite(k[j, 2]) or k[j, 2] < CONF:
        return None
    return k[j, :2]


def phone_pose(k: Optional[np.ndarray], box: list[float], hand_at_face: bool = True) -> Optional[str]:
    """The phone cue a pose shows, or None.

    ``hands_in_front``: the head is bowed (the nose at or below a quarter of a shoulder width above
    the shoulder line) and both wrists are close together between the shoulders and the hips, as
    when a phone is held in both hands. ``hand_at_face``: one wrist is within 0.6 shoulder widths of
    the nose, as when a phone is held to the ear or the face. Without a nose and both shoulders
    nothing is read.
    """
    if k is None:
        return None
    k = np.asarray(k, np.float32)
    nose, ls, rs = _pt(k, NOSE), _pt(k, LSH), _pt(k, RSH)
    if nose is None or ls is None or rs is None:
        return None
    sh_y = (ls[1] + rs[1]) / 2
    sw = max(abs(float(ls[0] - rs[0])), 0.2 * max(1.0, box[3] - box[1]))
    lw, rw = _pt(k, LWR), _pt(k, RWR)
    for w in (lw, rw) if hand_at_face else ():
        if w is not None and float(np.linalg.norm(w - nose)) < 0.6 * sw:
            return "hand_at_face"
    if lw is None or rw is None:
        return None
    hips = [p for p in (_pt(k, LHIP), _pt(k, RHIP)) if p is not None]
    hip_y = float(np.mean([p[1] for p in hips])) if hips else box[1] + 0.8 * (box[3] - box[1])
    bowed = float(nose[1]) >= sh_y - 0.25 * sw
    together = float(np.linalg.norm(lw - rw)) < 0.6 * sw
    in_front = all(sh_y <= float(w[1]) <= hip_y for w in (lw, rw))
    return "hands_in_front" if bowed and together and in_front else None


def strict_count(boxes: list[list[float]], scores: list[float], min_score: float) -> int:
    """People counted strictly: confident boxes only, and a box lying at least 70 percent inside a
    larger kept box is taken for a duplicate of it."""
    keep: list[np.ndarray] = []
    order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
    for i in order:
        if scores[i] < min_score:
            continue
        b = np.asarray(boxes[i], np.float64)
        area = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        dup = False
        for kb in keep:
            iw = max(0.0, min(b[2], kb[2]) - max(b[0], kb[0]))
            ih = max(0.0, min(b[3], kb[3]) - max(b[1], kb[1]))
            if iw * ih / area >= 0.7:
                dup = True
                break
        if not dup:
            keep.append(b)
    return len(keep)


def crop(img: np.ndarray, box: list[float], pad: float = PAD) -> Optional[np.ndarray]:
    """The person's box with a margin, clipped to the frame; None when nothing is left."""
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1 = max(0, int(box[0] - pad * bw)), max(0, int(box[1] - pad * bh))
    x2, y2 = min(w, int(box[2] + pad * bw)), min(h, int(box[3] + pad * bh))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return img[y1:y2, x1:x2].copy()


def parse_phone(text: str) -> str:
    """The model's answer as yes, no or unsure; anything unreadable is unsure."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            raw = json.loads(m.group(0))
            if str(raw.get("hands_visible", "")).strip().lower() == "no":
                return "no"
            v = str(raw.get("phone_seen", raw.get("phone", ""))).strip().lower()
            return v if v in ("yes", "no") else "unsure"
        except (json.JSONDecodeError, AttributeError):
            pass
    low = text.strip().lower()
    return "yes" if low.startswith("yes") else "no" if low.startswith("no") else "unsure"


def phone_box_ok(box: list[float], shape: tuple[int, ...]) -> bool:
    """Whether a person box is large enough, and clear of the frame's side edges, to ask about a phone."""
    x1, y1, x2, y2 = (float(v) for v in box)
    width = shape[1]
    return x2 - x1 >= PHONE_MIN_W and y2 - y1 >= PHONE_MIN_H and x1 > PHONE_EDGE_PX and x2 < width - PHONE_EDGE_PX


def person_only(img: np.ndarray, box: list[float], pad: float = 0.15) -> Optional[np.ndarray]:
    """A crop around one person in which everything outside their own box is grey, so the vision
    model judges that person and not the neighbour beside them."""
    if img is None:
        return None
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    a, b, c, d = max(0, int(x1 - pad * w)), max(0, int(y1 - pad * h)), min(W, int(x2 + pad * w)), min(H, int(y2 + pad * h))
    if c - a < 8 or d - b < 8:
        return None
    out = np.full((d - b, c - a, 3), 127, np.uint8)
    ix1, iy1, ix2, iy2 = max(int(x1), a), max(int(y1), b), min(int(x2), c), min(int(y2), d)
    out[iy1 - b:iy2 - b, ix1 - a:ix2 - a] = img[iy1:iy2, ix1:ix2]
    return out


class VlmCheck:
    """Asks the local vision model one question about a crop, on a background thread, so a second
    look never holds up the frame loop. The host is checked with ``check_egress`` first, so on a
    campus site no crop can leave the lab network."""

    def __init__(self, base_url: str, model: str, data_class: str, lab_hosts: tuple[str, ...] = (), timeout: float = 30.0,
                 workers: int = 3):
        from parallax.orchestrator.llm import check_egress

        check_egress("openai_compatible", base_url, data_class, lab_hosts)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.name = f"vlm:{model}"
        # The model server answers a few requests at once; Tier 1 phone looks need more than one at a time.
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="anomaly-vlm")

    def ask(self, image: np.ndarray, prompt: str) -> str:
        import cv2
        import httpx

        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("could not encode the crop")
        body = {
            "model": self.model, "temperature": 0, "max_tokens": 80,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}},
                {"type": "text", "text": prompt},
            ]}],
        }
        r = httpx.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content") or ""

    def submit(self, image: np.ndarray, prompt: str) -> Future:
        return self.pool.submit(self.ask, image, prompt)


class CrowdWatch:
    """Per camera people counts: the running median, the sustained over-limit spell, and the
    strict counts Tier 2 recounts from."""

    def __init__(self, cfg, fps: float):
        self.cfg = cfg
        self.fps = fps
        self.baseline: dict[str, deque] = {}
        self.recent: dict[str, deque] = {}
        self.over_since: dict[str, Optional[float]] = {}
        self.under_since: dict[str, Optional[float]] = {}
        self.peak: dict[str, int] = {}
        self.last_flag: dict[str, float] = {}
        self.median_cache: dict[str, tuple[float, Optional[float]]] = {}

    def limit(self, camera_id: str, ts: float) -> tuple[Optional[float], str, Optional[float]]:
        """(limit, basis, median): the camera's capacity when configured, else the median rule
        once the camera has enough occupied history, else no limit."""
        cap = self.cfg.crowding_capacity.get(camera_id)
        base = self.baseline.get(camera_id)
        med = None
        cached = self.median_cache.get(camera_id)
        if cached is not None and ts - cached[0] < 1.0:
            med = cached[1]
        elif base:
            span = base[-1][0] - base[0][0]
            med = float(np.median([n for _, n in base])) if span >= self.cfg.crowding_warmup_seconds else None
            self.median_cache[camera_id] = (ts, med)
        if cap:
            return float(cap), "capacity", med
        if med is None:
            return None, "warming_up", None
        return max(float(self.cfg.crowding_min_people), self.cfg.crowding_median_multiple * med), "median", med

    def update(self, camera_id: str, ts: float, boxes: list[list[float]], scores: list[float]) -> Optional[dict[str, Any]]:
        """Record one frame. Returns the facts of a crowding spell when one has lasted long enough."""
        n = len(boxes)
        recent = self.recent.setdefault(camera_id, deque(maxlen=int(self.fps * max(60.0, 3 * self.cfg.crowding_sustain_seconds)) + 1))
        recent.append((ts, n, strict_count(boxes, scores, self.cfg.crowding_min_score)))
        lim, basis, med = self.limit(camera_id, ts)
        if n > 0:
            base = self.baseline.setdefault(camera_id, deque())
            base.append((ts, n))
            while base and ts - base[0][0] > self.cfg.crowding_baseline_seconds:
                base.popleft()
        if lim is None:
            return None
        if n >= lim:
            if self.over_since.get(camera_id) is None:
                self.over_since[camera_id] = ts
                self.peak[camera_id] = n
            self.under_since[camera_id] = None
            self.peak[camera_id] = max(self.peak.get(camera_id, 0), n)
        else:
            # A dip of a few seconds (people hidden for a moment) does not end the spell.
            if self.under_since.get(camera_id) is None:
                self.under_since[camera_id] = ts
            if ts - self.under_since[camera_id] > 3.0:
                self.over_since[camera_id] = None
            return None
        start = self.over_since[camera_id]
        if ts - start < self.cfg.crowding_sustain_seconds:
            return None
        last = self.last_flag.get(camera_id)
        if last is not None and ts - last < self.cfg.crowding_cooldown_seconds:
            return None
        self.last_flag[camera_id] = ts
        counts = [c for t, c, _ in recent if t >= start]
        return {"start": start, "count_now": n, "count_peak": self.peak.get(camera_id, n), "count_median": float(np.median(counts)),
                "limit": round(float(lim), 1), "basis": basis, "camera_median": None if med is None else round(med, 1),
                "sustained_seconds": round(ts - start, 1)}

    def recount(self, camera_id: str, start: float, end: float) -> tuple[Optional[float], int]:
        """The median strict count over the window's frames, and how many frames it used."""
        vals = [s for t, _, s in self.recent.get(camera_id, ()) if start <= t <= end]
        return (float(np.median(vals)) if vals else None), len(vals)
