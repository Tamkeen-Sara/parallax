"""Synthetic multi-camera, multi-day footage with ground truth.

This generator exists so that every pipeline can be exercised end to end on any machine,
including ones that cannot download CHIRLA or CUHK Avenue. It is a test harness, not a
substitute for real footage, and results on it must never be reported as research results.

What it renders:
- Three non-overlapping cameras, each with its own background and lighting, so per-camera
  normalisation has a real camera bias to remove.
- Two recording days. Seven people. Several people are in view at once and cross each other,
  so trackers must cope with occlusion and identity switches.
- Three people change clothes between day 1 and day 2, so appearance alone fails across days
  and the gait channel has to carry the match.
- One person appears only on day 2, so the open-set path must create a new identity instead of
  forcing a match.
- A bag is left behind on day 1 and a person falls on day 2, for Module 1 and the orchestrator.

Each video gets a sidecar JSON with per-frame ground-truth identities, boxes and COCO-17
keypoints, plus the scripted events.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

W, H = 640, 360
FPS = 10
DURATION_S = 90

COLORS = {
    "navy": (110, 40, 20),
    "red": (40, 40, 200),
    "green": (60, 150, 50),
    "white": (225, 225, 225),
    "black": (30, 30, 30),
    "yellow": (40, 200, 230),
    "grey": (130, 130, 130),
    "maroon": (40, 20, 120),
    "sky": (220, 170, 90),
    "brown": (40, 70, 120),
    "beige": (150, 190, 215),
    "orange": (30, 120, 240),
}
SKIN = [(140, 170, 205), (110, 145, 185), (90, 120, 160), (120, 160, 200)]


@dataclass
class PersonSpec:
    pid: str
    height: float  # nominal height in pixels at scale 1
    leg_ratio: float
    stride_hz: float
    arm_swing: float
    shoulder_ratio: float
    skin: tuple[int, int, int]
    outfits: dict[int, tuple[str, str]]  # day -> (upper colour name, lower colour name)
    days: list[int]


PEOPLE = [
    PersonSpec("P_A", 150, 0.47, 0.85, 0.35, 0.26, SKIN[0], {1: ("navy", "grey"), 2: ("navy", "grey")}, [1, 2]),
    PersonSpec("P_B", 160, 0.55, 1.25, 0.15, 0.30, SKIN[1], {1: ("red", "black"), 2: ("green", "beige")}, [1, 2]),
    PersonSpec("P_C", 140, 0.50, 1.05, 0.45, 0.22, SKIN[2], {1: ("white", "navy"), 2: ("maroon", "black")}, [1, 2]),
    PersonSpec("P_D", 155, 0.53, 0.95, 0.25, 0.28, SKIN[3], {1: ("yellow", "brown"), 2: ("yellow", "brown")}, [1, 2]),
    PersonSpec("P_E", 148, 0.58, 1.35, 0.40, 0.24, SKIN[0], {1: ("navy", "grey")}, [1]),
    PersonSpec("P_F", 165, 0.45, 1.15, 0.20, 0.31, SKIN[2], {2: ("orange", "navy")}, [2]),
    PersonSpec("P_G", 145, 0.51, 0.75, 0.30, 0.25, SKIN[1], {1: ("sky", "black"), 2: ("grey", "maroon")}, [1, 2]),
]

CAMERAS = {
    "cam01": {"name": "Main gate walkway", "bg": (88, 96, 92), "floor": (70, 78, 74), "light": 1.00, "scale": 1.00},
    "cam02": {"name": "Library corridor", "bg": (120, 104, 92), "floor": (96, 84, 76), "light": 0.85, "scale": 0.90},
    "cam03": {"name": "Cafeteria entrance", "bg": (84, 104, 122), "floor": (66, 82, 96), "light": 1.15, "scale": 1.08},
}
ROUTE = ["cam01", "cam02", "cam03"]


@dataclass
class Pass:
    pid: str
    camera: str
    t_enter: float
    direction: int  # +1 left to right, -1 right to left
    lane: float  # ground line offset in pixels
    speed: float
    action: Optional[str] = None  # "drop_bag" or "fall"
    action_x: float = 0.5
    degrade: Optional[str] = None  # "occlusion" or "blur": the person cannot be recognised well on this pass
    strength: float = 0.5  # how much of the body the degradation covers, between 0 and 1


@dataclass
class Scene:
    day: int
    passes: list[Pass] = field(default_factory=list)


def _schedule(day: int, rng: np.random.Generator) -> Scene:
    scene = Scene(day)
    people = [p for p in PEOPLE if day in p.days]
    starts = {"P_A": 2, "P_B": 4, "P_C": 9, "P_D": 7, "P_E": 12, "P_F": 3, "P_G": 14}
    reverse = {"P_C", "P_E"} if day == 1 else {"P_B", "P_F"}
    for i, p in enumerate(people):
        t = starts[p.pid] + rng.uniform(-1, 1)
        route = ROUTE[::-1] if p.pid in reverse else ROUTE
        speed = 60 + 55 * p.stride_hz * p.leg_ratio  # pixels per second at scale 1
        for cam in route:
            direction = -1 if p.pid in reverse else 1
            lane = float(rng.uniform(0, 34))
            action = None
            if day == 1 and p.pid == "P_D" and cam == "cam02":
                action = "drop_bag"
            if day == 2 and p.pid == "P_G" and cam == "cam03":
                action = "fall"
            scene.passes.append(Pass(p.pid, cam, t, direction, lane, speed, action, 0.45))
            crossing = (W + 160) / (speed * CAMERAS[cam]["scale"])
            t += crossing + rng.uniform(3, 7)
    return scene


def _rot(pts: np.ndarray, center: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, -s], [s, c]])
    return (pts - center) @ R.T + center


def _skeleton(p: PersonSpec, x: float, ground: float, scale: float, phase: float, direction: int) -> np.ndarray:
    """Return COCO-17 keypoints (17, 2) for a walking figure."""
    Hh = p.height * scale
    leg = Hh * p.leg_ratio
    torso = Hh * (0.88 - p.leg_ratio) * 0.78
    head_r = Hh * 0.065
    sw = Hh * p.shoulder_ratio * 0.5
    hip = np.array([x, ground - leg])
    neck = hip - np.array([0, torso])
    head = neck - np.array([0, head_r * 1.6])
    amp = 0.42
    th1, th2 = amp * math.sin(phase), -amp * math.sin(phase)
    knee_bend1 = 0.35 * max(0.0, math.sin(phase + 1.2))
    knee_bend2 = 0.35 * max(0.0, math.sin(phase + 1.2 + math.pi))

    def leg_pts(th, bend, off):
        h = hip + np.array([off, 0])
        knee = h + np.array([math.sin(th) * leg * 0.5 * direction, math.cos(th) * leg * 0.5])
        ank = knee + np.array([math.sin(th - bend) * leg * 0.5 * direction, math.cos(th - bend) * leg * 0.5])
        return h, knee, ank

    lh, lk, la = leg_pts(th1, knee_bend1, -sw * 0.35)
    rh, rk, ra = leg_pts(th2, knee_bend2, sw * 0.35)
    arm = Hh * 0.17
    a1, a2 = -p.arm_swing * math.sin(phase), p.arm_swing * math.sin(phase)
    ls, rs = neck + np.array([-sw, Hh * 0.02]), neck + np.array([sw, Hh * 0.02])
    le = ls + np.array([math.sin(a1) * arm * direction, math.cos(a1) * arm])
    lw = le + np.array([math.sin(a1 * 1.3) * arm * direction, math.cos(a1 * 1.3) * arm])
    re = rs + np.array([math.sin(a2) * arm * direction, math.cos(a2) * arm])
    rw = re + np.array([math.sin(a2 * 1.3) * arm * direction, math.cos(a2 * 1.3) * arm])
    eye_dx = head_r * 0.35 * direction
    nose = head + np.array([head_r * 0.6 * direction, 0])
    kps = np.array(
        [
            nose,
            head + np.array([eye_dx, -head_r * 0.25]),
            head + np.array([eye_dx * 0.4, -head_r * 0.25]),
            head + np.array([-head_r * 0.2 * direction, 0]),
            head + np.array([-head_r * 0.6 * direction, 0]),
            ls,
            rs,
            le,
            re,
            lw,
            rw,
            lh,
            rh,
            lk,
            rk,
            la,
            ra,
        ],
        dtype=np.float64,
    )
    return kps


def _draw_person(img: np.ndarray, kps: np.ndarray, p: PersonSpec, day: int, scale: float, light: float) -> None:
    upper, lower = p.outfits[day]
    uc = tuple(int(min(255, c * light)) for c in COLORS[upper])
    lc = tuple(int(min(255, c * light)) for c in COLORS[lower])
    sk = tuple(int(min(255, c * light)) for c in p.skin)
    Hh = p.height * scale
    th_leg = max(2, int(Hh * 0.075))
    th_arm = max(2, int(Hh * 0.05))
    k = kps.astype(int)
    for a, b in [(11, 13), (13, 15), (12, 14), (14, 16)]:
        cv2.line(img, tuple(k[a]), tuple(k[b]), lc, th_leg, cv2.LINE_AA)
    torso = np.array([k[5], k[6], k[12], k[11]])
    cv2.fillConvexPoly(img, torso, uc, cv2.LINE_AA)
    cv2.polylines(img, [torso], True, uc, max(2, int(Hh * 0.04)), cv2.LINE_AA)
    for a, b in [(5, 7), (7, 9), (6, 8), (8, 10)]:
        cv2.line(img, tuple(k[a]), tuple(k[b]), uc, th_arm, cv2.LINE_AA)
    head_c = ((kps[3] + kps[0]) / 2).astype(int)
    cv2.circle(img, tuple(head_c), max(3, int(Hh * 0.065)), sk, -1, cv2.LINE_AA)


def _background(cam: str, rng: np.random.Generator) -> np.ndarray:
    c = CAMERAS[cam]
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = c["bg"]
    img[int(H * 0.55):] = c["floor"]
    for i in range(0, W, 80):
        cv2.line(img, (i, int(H * 0.55)), (i - 120, H), tuple(int(v * 0.85) for v in c["floor"]), 1)
    seed = sum(ord(ch) for ch in cam)
    r = np.random.default_rng(seed)
    for _ in range(5):
        x0, y0 = int(r.uniform(0, W - 120)), int(r.uniform(10, H * 0.35))
        w, h = int(r.uniform(40, 120)), int(r.uniform(30, 80))
        col = tuple(int(v) for v in np.clip(np.array(c["bg"]) + r.integers(-40, 40, 3), 0, 255))
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), col, -1)
    return img


def _bbox(kps: np.ndarray, pad: float) -> list[float]:
    x1, y1 = kps.min(0) - pad
    x2, y2 = kps.max(0) + pad
    return [float(max(0, x1)), float(max(0, y1)), float(min(W - 1, x2)), float(min(H - 1, y2))]


def _degrade(img: np.ndarray, box: list[float], kind: str, strength: float = 0.5) -> None:
    """Make a person hard to recognise: a cart in front of the lower body, or a heavy blur."""
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if kind == "occlusion":
        top = y2 - int(h * 0.75 * max(0.0, min(1.0, strength)))
        cv2.rectangle(img, (x1 + int(w * 0.08), top), (x2 - int(w * 0.08), y1 + int(h * 0.97)), (70, 110, 95), -1)
    elif kind == "blur":
        region = img[max(0, y1):y2, max(0, x1):x2]
        if region.size:
            img[max(0, y1):y2, max(0, x1):x2] = cv2.GaussianBlur(region, (0, 0), max(3.0, w / 3.0))


def render_video(
    cam: str,
    day: int,
    scene: Scene,
    out_dir: Path,
    start: datetime,
    seed: int,
    duration_s: int = DURATION_S,
    cast: Optional[list[PersonSpec]] = None,
) -> dict:
    rng = np.random.default_rng(seed)
    bg = _background(cam, rng)
    cinfo = CAMERAS[cam]
    stamp = start.strftime("%Y%m%dT%H%M%S")
    path = out_dir / f"{cam}_{stamp}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    people = {p.pid: p for p in (cast or PEOPLE)}
    passes = [ps for ps in scene.passes if ps.camera == cam]
    gt_frames: dict[str, list] = {}
    events = []
    objects = []
    bag_state: Optional[dict] = None
    for f in range(FPS * duration_s):
        t = f / FPS
        img = bg.copy()
        drawn = []
        for ps in passes:
            p = people[ps.pid]
            scale = cinfo["scale"] * (0.85 + ps.lane / 160)
            dt = t - ps.t_enter
            if dt < 0:
                continue
            x0 = -70 if ps.direction > 0 else W + 70
            x = x0 + ps.direction * ps.speed * cinfo["scale"] * dt
            ground = H * 0.82 + ps.lane
            action_x = W * ps.action_x
            fall_ang = 0.0
            if ps.action == "fall":
                t_reach = abs(action_x - x0) / (ps.speed * cinfo["scale"])
                if dt >= t_reach:
                    x = action_x
                    fall_ang = min(1.0, (dt - t_reach) / 0.8) * (math.pi / 2) * 0.95
                    if not any(e["kind"] == "fall" for e in events):
                        events.append({"kind": "fall", "frame": f, "ts_offset": t, "person": ps.pid})
            if (ps.direction > 0 and x > W + 80) or (ps.direction < 0 and x < -80):
                continue
            phase = 2 * math.pi * p.stride_hz * dt if fall_ang == 0 else 0.3
            kps = _skeleton(p, x, ground, scale, phase, ps.direction)
            if fall_ang > 0:
                pivot = (kps[15] + kps[16]) / 2
                kps = _rot(kps, pivot, -fall_ang * ps.direction)
                floor_y = ground
                kps[:, 1] = np.minimum(kps[:, 1], floor_y)
            if ps.action == "drop_bag" and bag_state is None and abs(x - action_x) < ps.speed * cinfo["scale"] / FPS:
                bw, bh = int(22 * scale), int(18 * scale)
                bx = int(x - ps.direction * 20 * scale)
                bag_state = {"bbox": [bx - bw // 2, int(ground - bh), bx + bw // 2, int(ground)], "frame": f}
                events.append({"kind": "abandoned_object", "frame": f, "ts_offset": t, "owner": ps.pid})
                objects.append({"label": "bag", "appear_frame": f, "bbox": bag_state["bbox"]})
            drawn.append((ground, p, kps, scale, ps))
        if bag_state is not None:
            x1, y1, x2, y2 = bag_state["bbox"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (35, 45, 60), -1)
            cv2.rectangle(img, (x1 + 4, y1 - 5), (x2 - 4, y1), (25, 30, 40), 2)
        drawn.sort(key=lambda d: d[0])
        frame_gt = []
        boxes = []
        for ground, p, kps, scale, ps in drawn:
            _draw_person(img, kps, p, day, scale, cinfo["light"])
            pad = p.height * scale * 0.07
            box = _bbox(kps, pad)
            boxes.append(box)
            if ps.degrade:
                _degrade(img, box, ps.degrade, ps.strength)
            conf = np.full((17, 1), 0.9)
            if ps.degrade:
                # Behind a cart or out of focus the pose model is unsure of the body, so the gait channel has little to use.
                conf[:] = 0.1
            frame_gt.append({"id": p.pid, "bbox": box, "kps": np.hstack([kps, conf]).round(1).tolist()})
        for i, g in enumerate(frame_gt):
            occ = 0.0
            b = g["bbox"]
            for j, o in enumerate(boxes[i + 1:], start=i + 1):
                ix = max(0, min(b[2], o[2]) - max(b[0], o[0]))
                iy = max(0, min(b[3], o[3]) - max(b[1], o[1]))
                occ = max(occ, ix * iy / max(1.0, (b[2] - b[0]) * (b[3] - b[1])))
            g["occluded"] = round(occ, 3)
        if frame_gt:
            gt_frames[str(f)] = frame_gt
        img = np.clip(img.astype(np.float32) * cinfo["light"] + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        writer.write(img)
    writer.release()
    sidecar = {
        "camera_id": cam,
        "camera_name": cinfo["name"],
        "day": day,
        "start_time": start.isoformat(),
        "fps": FPS,
        "width": W,
        "height": H,
        "frames": gt_frames,
        "events": events,
        "objects": objects,
        "synthetic": True,
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    return {"camera_id": cam, "source": str(path), "start_time": start.isoformat(), "day": day}


def generate(out_dir: str | Path = "data/demo/videos", seed: int = 7, base_date: str = "2026-09-01T09:00:00", duration_s: int = DURATION_S) -> list[dict]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = datetime.fromisoformat(base_date)
    made = []
    for day in (1, 2):
        scene = _schedule(day, rng)
        start = base + timedelta(days=day - 1)
        for i, cam in enumerate(ROUTE):
            made.append(render_video(cam, day, scene, out, start, seed * 10 + day * 3 + i, duration_s))
    (out / "index.json").write_text(json.dumps(made, indent=2))
    return made


# The companion scenario (Task 2.11). A walks with B on days 1 to 3 and with C on days 4 to 6. On day 7
# A walks with B again, but B is behind a cart (or out of focus), so B cannot be recognised from
# appearance or gait. C walks alone, the other way, at the same time, so C is ruled out, and B is
# the one person who is both plausible and a known companion of A. D is a stranger who is also
# hard to recognise on day 7 but walks alone, which the prior must not help. N is a newcomer.
COMPANION_CAST = [
    PersonSpec("P_A", 150, 0.47, 0.85, 0.35, 0.26, SKIN[0], {d: ("navy", "grey") for d in range(1, 8)}, list(range(1, 8))),
    PersonSpec("P_B", 160, 0.55, 0.85, 0.15, 0.30, SKIN[1], {d: ("red", "black") for d in range(1, 8)}, list(range(1, 8))),
    PersonSpec("P_C", 140, 0.50, 0.85, 0.45, 0.22, SKIN[2], {d: ("green", "beige") for d in range(1, 8)}, list(range(1, 8))),
    PersonSpec("P_D", 155, 0.53, 0.95, 0.25, 0.28, SKIN[3], {d: ("yellow", "brown") for d in range(1, 8)}, list(range(1, 8))),
    PersonSpec("P_N", 148, 0.50, 1.10, 0.30, 0.24, SKIN[0], {7: ("sky", "maroon")}, [7]),
]
COMPANION_CAMERAS = ["cam01"]
COMPANION_DAYS = 7


def _companion_schedule(day: int, rng: np.random.Generator, degrade: str = "occlusion", strength: float = 0.5) -> Scene:
    scene = Scene(day)
    by = {p.pid: p for p in COMPANION_CAST}

    def speed_of(pid: str) -> float:
        return 60 + 55 * by[pid].stride_hz * by[pid].leg_ratio

    def add(pid: str, t: float, speed: Optional[float] = None, lane: Optional[float] = None, d: Optional[str] = None, direction: int = 1) -> None:
        ps = Pass(pid, "cam01", t, direction, float(lane if lane is not None else rng.uniform(0, 30)), speed or speed_of(pid), None, 0.45, d)
        ps.strength = strength
        scene.passes.append(ps)

    partner = "P_B" if day <= 3 or day == 7 else "P_C"
    loner = "P_C" if partner == "P_B" else "P_B"
    sp = speed_of("P_A")
    lane = float(rng.uniform(0, 12))
    add("P_A", 2.0, sp, lane)
    # The companion walks a clear body width behind and to the side, at the same pace.
    add(partner, 3.0, sp, lane + 20, degrade if day == 7 else None)
    if day == 7:
        add("P_C", 2.0, None, None, None, -1)  # C alone, the other way, in view while A and B pass
        add("P_D", 16.0, None, None, degrade)  # a stranger, alone and hard to recognise
        add("P_N", 29.0)  # a newcomer, alone
    else:
        add(loner, 15.0)
        add("P_D", 28.0)
    return scene


def generate_companion(
    out_dir: str | Path = "data/demo_companion/videos",
    seed: int = 11,
    base_date: str = "2026-09-01T09:00:00",
    duration_s: int = 42,
    degrade: str = "occlusion",
    strength: float = 0.5,
) -> list[dict]:
    """Render the seven day companion scenario. It is synthetic, so its numbers are never research results."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = datetime.fromisoformat(base_date)
    made = []
    for day in range(1, COMPANION_DAYS + 1):
        scene = _companion_schedule(day, rng, degrade, strength)
        start = base + timedelta(days=day - 1)
        for i, cam in enumerate(COMPANION_CAMERAS):
            made.append(render_video(cam, day, scene, out, start, seed * 10 + day * 3 + i, duration_s, COMPANION_CAST))
    (out / "index.json").write_text(json.dumps(made, indent=2))
    return made


if __name__ == "__main__":
    for m in generate():
        print(m)
