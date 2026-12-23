"""Behaviour records for the classroom analytics, labelled by the local vision model.

The class analytics (phones out, heads down, teacher activity, posture, laptops and bags) read
``behaviour`` records: one person at one moment on one camera, with role, posture, activity, teacher
activity and objects in the ground truth vocabulary. Nothing in the live pipeline writes them, so
this module produces them. At a fixed interval it takes a frame of each classroom camera, finds the
people Module 2 tracked at that moment (their stored boxes), crops each one and asks the vision
model on the lab network (Qwen3-VL-2B, ``agent.vlm_base_url``) for the labels.

Records carry ``producer="model"`` and the person's pseudonymous key (their Module 2 id, or the
tracklet when it has none). The labels are a model's reading of a small crop, not a fact, and are
never used for an alert. A sample already labelled is skipped, so a run can be stopped and resumed.
The model host is checked with ``check_egress``, so on a campus site no crop can leave the lab network.
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any, Callable, Iterable, Optional

import numpy as np

from parallax.analytics import campus, public
from parallax.orchestrator.llm import check_egress
from parallax.pipelines.gt.labels import ACTIVITY, OBJECT_CLASS, POSTURE, TEACHER_ACTIVITY

PROMPT = (
    "The image is one person cut from a classroom CCTV frame. Reply with one line of JSON only, no other text:\n"
    '{"role": "student" or "teacher", "posture": one of sitting, standing, walking, '
    '"activity": one of using_phone, using_laptop, writing, reading, hand_raised, talking, head_down, none, '
    '"teacher_activity": one of at_board, writing_on_board, presenting, explaining, none, '
    '"objects": a list from bag, backpack, laptop, '
    '"upper_type": one of shirt, t_shirt, kameez, kurta, jacket, sweater, coat, other, cannot_see, '
    '"upper_colour": one colour from black, white, grey, blue, red, green, yellow, orange, pink, purple, brown, beige, multicolour, '
    '"lower_type": one of trousers, jeans, shalwar, skirt, shorts, other, cannot_see, '
    '"lower_colour": one colour from the same list or cannot_see, '
    '"outer_layer": one of none, jacket, coat, shawl, dupatta, chador, abaya, other, '
    '"head_covering": one of none, cap, hijab, scarf, turban, other, cannot_see, '
    '"face_covering": one of none, partial, full, cannot_see}\n'
    "A teacher usually stands at the front of the room facing the students; most people are students. "
    "Say using_phone only when a phone is clearly held in the person's hand. When unsure of a field, use none."
)
# Share of the box width and height added around a person, so the model sees hands and the desk.
PAD = 0.25
# A stored box sample counts for a moment only if it is this close in time.
BOX_REACH_S = 1.5


class LabelError(RuntimeError):
    """The vision model could not be reached or gave no usable answer."""


def parse_labels(text: str) -> dict[str, Any]:
    """Read the model's answer into the behaviour vocabulary. Anything outside it becomes the safe
    default (student, sitting, none), so a confused answer can never invent a category."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise LabelError("the answer held no JSON object")
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise LabelError(f"the answer was not valid JSON ({e.msg})") from e

    def pick(key: str, allowed: Iterable[str], default: str) -> str:
        v = str(raw.get(key, default)).strip().lower().replace(" ", "_")
        return v if v in allowed else default

    role = pick("role", campus.ROLES, "student")
    posture = pick("posture", POSTURE, "sitting")
    activity = pick("activity", ACTIVITY, "none")
    teacher_activity = pick("teacher_activity", TEACHER_ACTIVITY, "none") if role == "teacher" else "none"
    objs = raw.get("objects") or []
    objects = sorted({str(o).strip().lower() for o in objs if str(o).strip().lower() in OBJECT_CLASS}) if isinstance(objs, list) else []
    # Attire in the ground truth vocabulary. A value outside it is left out rather than guessed, so
    # the record holds only what the model actually named.
    attire = {}
    for key, allowed in campus.ATTIRE_VOCAB.items():
        v = str(raw.get(key, "")).strip().lower().replace(" ", "_").replace("-", "_")
        if v and v != "unset" and v in allowed:
            attire[key] = v
    return {"role": role, "posture": posture, "activity": activity if role == "student" else "none",
            "teacher_activity": teacher_activity, "objects": objects, "attire": attire}


class VlmLabeller:
    def __init__(self, base_url: str, model: str, data_class: str, lab_hosts: tuple[str, ...] = (), timeout: float = 120.0):
        check_egress("openai_compatible", base_url, data_class, lab_hosts)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def label(self, crop: np.ndarray) -> dict[str, Any]:
        import cv2
        import httpx

        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise LabelError("could not encode the crop")
        body = {
            "model": self.model, "temperature": 0, "max_tokens": 260,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}},
                {"type": "text", "text": PROMPT},
            ]}],
        }
        try:
            r = httpx.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout)
        except httpx.TransportError as e:
            raise LabelError(f"{self.base_url} did not answer ({type(e).__name__})") from e
        if r.status_code >= 400:
            raise LabelError(f"{self.base_url} returned {r.status_code}")
        return parse_labels(r.json()["choices"][0]["message"].get("content") or "")


def people_at(ctx: Any, camera_id: str, ts: float) -> list[tuple[str, list[float]]]:
    """Each person Module 2 tracked on a camera at a moment, with their stored box nearest that moment."""
    out = []
    for t in public._tracklets(ctx, ts, ts, camera_id):
        tb = ctx.store.get("track_boxes", t["tracklet_id"])
        if not tb or not tb.get("ts"):
            continue
        times = np.asarray(tb["ts"], np.float64)
        i = int(np.argmin(np.abs(times - ts)))
        if abs(times[i] - ts) <= BOX_REACH_S:
            out.append((public.person_key(t), [float(v) for v in tb["boxes"][i]]))
    return out


def crop(img: np.ndarray, box: list[float], scale: float = 1.0) -> Optional[np.ndarray]:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (v * scale for v in box)
    px, py = (x2 - x1) * PAD, (y2 - y1) * PAD
    a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
    c, d = min(w, int(x2 + px)), min(h, int(y2 + py))
    return img[b:d, a:c] if c - a >= 8 and d - b >= 8 else None


def label_range(ctx: Any, cameras: list[str], ts_from: float, ts_to: float, every_s: float,
                frame_at: Callable[[str, float], Optional[tuple[np.ndarray, float]]], labeller,
                say: Callable[[str], None] = lambda _m: None) -> dict[str, int]:
    """Label every tracked person on each camera every ``every_s`` seconds of [ts_from, ts_to].

    ``frame_at(camera_id, ts)`` returns the frame and the factor from stored box coordinates to its
    pixels, or None when no recording covers the moment."""
    counts = {"samples": 0, "people": 0, "labelled": 0, "skipped_done": 0, "failed": 0, "no_frame": 0}
    ctx.log.append("behaviour_labelling_started", "analytics", {"cameras": cameras, "ts_from": ts_from, "ts_to": ts_to,
                                                                 "every_s": every_s, "model": getattr(labeller, "model", None)})
    for cam in cameras:
        t = ts_from
        while t <= ts_to:
            people = people_at(ctx, cam, t)
            counts["samples"] += 1
            todo = [(p, b) for p, b in people if ctx.store.get("behaviour", campus._rid("b", cam, float(t), p)) is None]
            counts["skipped_done"] += len(people) - len(todo)
            if todo:
                got = frame_at(cam, t)
                if got is None:
                    counts["no_frame"] += 1
                else:
                    img, scale = got
                    for person, box in todo:
                        counts["people"] += 1
                        c = crop(img, box, scale)
                        if c is None:
                            continue
                        try:
                            lab = labeller.label(c)
                        except LabelError as e:
                            counts["failed"] += 1
                            ctx.log.append("behaviour_label_failed", "analytics", {"camera_id": cam, "ts": t, "error": str(e)})
                            continue
                        campus.record_behaviour(ctx, cam, float(t), person, lab["role"], lab["posture"], lab["activity"],
                                                lab["teacher_activity"], lab["objects"], producer="model", attire=lab.get("attire") or None)
                        counts["labelled"] += 1
            t += every_s
        say(f"{cam}: {counts}")
    ctx.log.append("behaviour_labelling_finished", "analytics", dict(counts))
    return counts


def recording_frames(ctx: Any) -> Callable[[str, float], Optional[tuple[np.ndarray, float]]]:
    """A ``frame_at`` that reads the camera's own recording, as the clip cutter does."""
    from parallax.live.clips import ClipError, _recording_for

    def frame_at(camera_id: str, ts: float):
        import cv2

        try:
            feed = _recording_for(ctx, camera_id, ts)
        except ClipError:
            return None
        try:
            if not feed.start_ts <= ts <= feed.start_ts + feed.duration:
                return None
            feed.cap.set(cv2.CAP_PROP_POS_FRAMES, int((ts - feed.start_ts) * feed.fps))
            ok, img = feed.cap.read()
            if not ok:
                return None
            size = feed.cam.frame_size
            scale = img.shape[1] / float(size[0]) if size else 1.0
            return img, scale
        finally:
            feed.close()

    return frame_at
