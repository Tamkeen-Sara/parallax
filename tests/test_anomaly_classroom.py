"""Module 1 classroom kinds (crowding, phone use in class) and the Tier 2 recheck of abandoned objects.

Every model here is a stand-in: the vision model is a fixed answer returned from a finished future,
and the timetable is a small object that says whether a class is running. They test the cascade's
logic only and say nothing about how well the real models work.
"""

from concurrent.futures import Future
from datetime import time
from types import SimpleNamespace

import numpy as np

from parallax.alerts.engine import Signal, _severity
from parallax.alerts.rules import AlertRule
from parallax.core.config import AgentConfig, CascadeConfig
from parallax.core.timetable import Slot as TimetableSlot
from parallax.core.schemas import BBox, EventStatus, Observation, Severity
from parallax.modules.anomaly.classroom import parse_phone, phone_pose, strict_count
from parallax.modules.anomaly.module import AnomalyModule
from parallax.modules.base import FrameContext


class Log:
    def __init__(self):
        self.rows = []

    def append(self, kind, actor, payload):
        self.rows.append((kind, payload))


def module(fps: float = 2.0, **cascade) -> AnomalyModule:
    settings = SimpleNamespace(cascade=CascadeConfig(**cascade), perception=SimpleNamespace(sample_fps=fps), timetable=None,
                               agent=AgentConfig(vlm_base_url=None), data_class="campus")
    m = AnomalyModule()
    m.load(SimpleNamespace(settings=settings, bundle_dir=lambda a, b: None, log=Log(), store=None))
    return m


def person(i: int, ts: float, box, k=None, score: float = 0.9, tid: int = 1) -> Observation:
    return Observation(camera_id="cr01", frame_idx=i, ts=ts, local_track_id=tid, bbox=BBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
                       score=score, keypoints=None if k is None else k.tolist())


def frame(m: AnomalyModule, i: int, ts: float, persons, image=None):
    img = image if image is not None else np.zeros((480, 640, 3), np.uint8)
    return m.on_frame(FrameContext("cr01", i, ts, img, persons, []))


def crowd_boxes(n: int, dup: int = 0) -> list[list[float]]:
    """n people side by side, plus dup boxes lying inside the first ones (a tiled detector's duplicates)."""
    boxes = [[10.0 + 30 * j, 100.0, 35.0 + 30 * j, 200.0] for j in range(n)]
    boxes += [[12.0 + 30 * j, 110.0, 33.0 + 30 * j, 190.0] for j in range(dup)]
    return boxes


def pose(kind: str) -> tuple[np.ndarray, list[float]]:
    """A seated person seen from the front, 200 px tall: hands together in front with the head bowed,
    a hand at the face, or upright with the hands apart on the desk."""
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    k[5, :2], k[6, :2] = [270, 200], [330, 200]
    k[11, :2], k[12, :2] = [280, 320], [320, 320]
    if kind == "phone":
        k[0, :2] = [300, 195]
        k[9, :2], k[10, :2] = [295, 260], [305, 262]
    elif kind == "face":
        k[0, :2] = [300, 160]
        k[9, :2], k[10, :2] = [310, 170], [340, 300]
    else:
        k[0, :2] = [300, 150]
        k[9, :2], k[10, :2] = [240, 300], [360, 300]
    return k, [250.0, 130.0, 350.0, 330.0]


def test_the_phone_pose_reads_hands_in_front_and_hand_at_face_only():
    assert phone_pose(*pose("phone")) == "hands_in_front"
    assert phone_pose(*pose("face")) == "hand_at_face"
    assert phone_pose(*pose("upright")) is None
    k, b = pose("phone")
    k[0, 2] = 0.05  # the nose unreadable: nothing is read
    assert phone_pose(k, b) is None


def test_the_strict_count_drops_weak_and_duplicate_boxes():
    boxes = crowd_boxes(8, dup=4)
    assert strict_count(boxes, [0.9] * len(boxes), 0.5) == 8
    assert strict_count(boxes, [0.9] * 6 + [0.3] * 6, 0.5) == 6


def test_crowding_over_capacity_is_flagged_after_it_lasts_and_confirmed_by_the_recount():
    m = module(crowding_capacity={"cr01": 10}, crowding_sustain_seconds=20)
    flags = []
    for i in range(60):  # 30 s of 12 people
        ts = i / 2
        flags += frame(m, i, ts, [person(i, ts, b, tid=j) for j, b in enumerate(crowd_boxes(12))])
    crowd = [e for e in flags if e.kind == "crowding"]
    assert len(crowd) == 1 and crowd[0].tier == 1 and crowd[0].payload["basis"] == "capacity"
    assert crowd[0].payload["sustained_seconds"] >= 20 and crowd[0].severity == Severity.medium
    done = m.due_second_looks(60.0)
    assert [e.kind for e in done] == ["crowding"] and done[0].tier == 2
    assert done[0].status == EventStatus.confirmed and done[0].payload["tier2"]["recount_median"] >= 10


def test_crowding_made_of_duplicate_boxes_is_cleared_at_tier_2():
    m = module(crowding_capacity={"cr01": 10}, crowding_sustain_seconds=10)
    for i in range(40):
        ts = i / 2
        boxes = crowd_boxes(7, dup=5)
        frame(m, i, ts, [person(i, ts, b, tid=j) for j, b in enumerate(boxes)])
    ev = m.due_second_looks(60.0)[0]
    assert ev.kind == "crowding" and ev.status == EventStatus.closed_normal and ev.severity == Severity.info


def test_the_median_rule_waits_for_a_baseline_and_ignores_a_short_dip():
    m = module(crowding_sustain_seconds=10, crowding_warmup_seconds=120, crowding_min_people=10)
    i, ts, flags = 0, 0.0, []
    # A class of 30 walks in at once: no baseline yet, so no flag.
    for _ in range(100):
        flags += frame(m, i, ts, [person(i, ts, b, tid=j) for j, b in enumerate(crowd_boxes(10))])
        i, ts = i + 1, ts + 0.5
    for _ in range(200):  # the usual 10 for 100 s
        flags += frame(m, i, ts, [person(i, ts, b, tid=j) for j, b in enumerate(crowd_boxes(10))])
        i, ts = i + 1, ts + 0.5
    assert not [e for e in flags if e.kind == "crowding"]
    for n in [20] * 10 + [5] * 2 + [20] * 20:  # a surge to 20 with a one second dip
        flags += frame(m, i, ts, [person(i, ts, b, tid=j) for j, b in enumerate(crowd_boxes(n))])
        i, ts = i + 1, ts + 0.5
    crowd = [e for e in flags if e.kind == "crowding"]
    assert len(crowd) == 1 and crowd[0].payload["basis"] == "median" and crowd[0].payload["camera_median"] == 10.0


def Slot():
    """A real timetable slot, so the phone event reads its label the way it does on a live site."""
    return TimetableSlot(room="A-101", weekday=0, start=time(9, 0), end=time(10, 0), section="BSDS-3A", course_code="CS-101")


def _phone_run(m: AnomalyModule, kind: str = "phone", seconds: float = 8.0):
    k, b = pose(kind)
    out = []
    for i in range(int(seconds * 2)):
        out += frame(m, i, i / 2, [person(i, i / 2, b, k)])
    return [e for e in out if e.kind == "phone_use"]


def _done(text: str) -> Future:
    f = Future()
    f.set_result(text)
    return f


def test_phone_use_is_flagged_only_during_a_class():
    m = module()
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: None)
    assert _phone_run(m) == []
    m = module()
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
    flags = _phone_run(m)
    assert len(flags) == 1 and flags[0].severity == Severity.low and flags[0].payload["class"] == "BSDS-3A CS-101"
    assert flags[0].payload["pose_cue"] == "hands_in_front" and flags[0].event_id in m.crops
    m = module()
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
    assert _phone_run(m, "upright") == []


def test_phone_use_second_look_follows_the_vision_model_stand_in():
    for answer, status in (('{"phone": "yes"}', EventStatus.confirmed), ('{"phone": "no"}', EventStatus.closed_normal),
                           ("I cannot tell", EventStatus.escalated)):
        m = module(phone_tier1="pose")
        m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
        m.vlm = SimpleNamespace(name="vlm:stand-in", submit=lambda img, prompt, a=answer: _done(a))
        ev = _phone_run(m)[0]
        done = m.due_second_looks(100.0)
        assert done == [ev] and ev.tier == 2 and ev.status == status
        assert ev.payload["tier2"]["specialist"] == "vlm:stand-in"
    assert ev.event_id not in m.crops


def test_phone_use_waits_for_a_slow_model_and_then_decides_from_the_pose():
    m = module(phone_tier1="pose")
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
    pending = Future()
    m.vlm = SimpleNamespace(name="vlm:stand-in", submit=lambda img, prompt: pending)
    ev = _phone_run(m)[0]
    assert m.due_second_looks(ev.ts_end + 3) == []  # still waiting for the model
    done = m.due_second_looks(ev.ts_end + 60)
    assert done == [ev] and "rule:pose-share" in ev.payload["tier2"]["specialist"] and ev.payload["tier2"]["error"]
    assert ev.status in (EventStatus.confirmed, EventStatus.escalated)


def test_parse_phone_reads_only_yes_or_no():
    assert parse_phone('<think>hmm</think>{"phone": "yes"}') == "yes"
    assert parse_phone('{"phone": "maybe"}') == "unsure"
    assert parse_phone("No.") == "no"


def test_an_abandoned_object_that_was_picked_up_is_cleared_at_tier_2():
    from parallax.core.schemas import Event

    m = module()
    for still_until, status in ((10.0, EventStatus.closed_normal), (19.0, EventStatus.escalated)):
        m.objects[("cr01", 5)] = {"last_ts": still_until}
        ev = Event(event_id=f"ev-o{still_until}", kind="abandoned_object", camera_id="cr01", ts_start=0.0, ts_end=8.0, frame_idx=0, score=0.6,
                   severity=Severity.medium, tier=1, source_module="anomaly", payload={"object_key": ["cr01", 5], "owner_tracklet": None})
        assert m.second_look(ev, now=20.0).status == status and ev.tier == 2


def test_an_anomaly_rule_can_take_the_event_severity():
    sig = Signal("anomaly", "cr01", 0.0, "ev1", "anomaly", {"event_kind": "phone_use", "outcome": "confirmed", "event_severity": "low"}, [])
    plain = AlertRule(name="Confirmed", kind="anomaly", condition={}, severity=Severity.high)
    own = AlertRule(name="Confirmed", kind="anomaly", condition={"use_event_severity": True}, severity=Severity.high)
    assert _severity(plain, sig) == "high" and _severity(own, sig) == "low"


class ModeStore:
    """Holds the class mode a teacher or operator set, the only record the phone check reads."""

    def __init__(self, mode):
        self.mode = mode

    def get(self, kind, key):
        if kind == "class_mode" and self.mode:
            return {"key": key, "mode": self.mode, "set_by": "operator"}
        return None


def test_the_class_mode_sets_how_serious_a_phone_is():
    severities = {}
    for mode in (None, "lecture", "closed_book", "open_book"):
        m = module()
        m.ctx.store = ModeStore(mode)
        m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
        flags = _phone_run(m)
        severities[mode] = flags[0].severity if flags else None
        if flags:
            assert flags[0].payload["class_mode"]["mode"] == (mode or "lecture")
    # Unset is a lecture at the configured severity; a closed-book quiz is high; open book raises nothing.
    assert severities == {None: Severity.low, "lecture": Severity.low, "closed_book": Severity.high, "open_book": None}


def test_a_student_whose_track_is_cut_is_not_flagged_again_at_the_same_desk():
    m = module()
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
    k, b = pose("phone")
    out = []
    # The same student at the same desk, as three tracks one after another (the tracker lost them twice).
    for tid, t0 in ((1, 0.0), (2, 20.0), (3, 40.0)):
        for i in range(16):
            ts = t0 + i / 2
            out += frame(m, int(ts * 2), ts, [person(int(ts * 2), ts, b, k, tid=tid)])
    assert len([e for e in out if e.kind == "phone_use"]) == 1
    # Someone at another desk is still flagged.
    far = [b[0] + 300, b[1], b[2] + 300, b[3]]
    k2 = k.copy()
    k2[:, 0] += 300
    out = []
    for i in range(16):
        ts = 60 + i / 2
        out += frame(m, int(ts * 2), ts, [person(int(ts * 2), ts, far, k2, tid=9)])
    assert len([e for e in out if e.kind == "phone_use"]) == 1


def test_a_hand_at_the_face_is_not_a_phone_cue_unless_turned_on():
    # On campus, a chin or cheek resting on a hand raised most phone events and none was a phone.
    m = module()
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
    assert _phone_run(m, "face") == []
    m = module(phone_hand_at_face=True)
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
    flags = _phone_run(m, "face")
    assert len(flags) == 1 and flags[0].payload["pose_cue"] == "hand_at_face"



def _scan_run(m: AnomalyModule, answers, seconds: float = 120.0, kind: str = "upright"):
    """One seated person for ``seconds``; the vision model stand-in answers in turn from ``answers``."""
    asked = []

    def submit(img, prompt):
        asked.append(img.shape)
        return _done(answers[min(len(asked) - 1, len(answers) - 1)])

    m.vlm = SimpleNamespace(name="vlm:stand-in", submit=submit)
    k, b = pose(kind)
    out = []
    for i in range(int(seconds * 2)):
        out += frame(m, i, i / 2, [person(i, i / 2, b, k)])
    return [e for e in out if e.kind == "phone_use"], asked


def test_the_vision_model_raises_phone_use_without_any_phone_pose_and_a_later_look_confirms_it():
    # The person sits upright with no phone pose at all: the pose rule would never fire, the model does.
    m = module()
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
    flags, asked = _scan_run(m, ['{"hands": "a phone", "phone": "yes"}'])
    assert len(flags) == 1 and flags[0].payload["tier1"].startswith("the vision model")
    assert len(asked) >= 2  # the first look and the later second look
    done = m.due_second_looks(1000.0)
    assert done == [flags[0]] and flags[0].status == EventStatus.confirmed


def test_a_no_from_the_vision_model_raises_nothing_and_looks_are_spaced_out():
    m = module(phone_scan_seconds=60.0)
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
    flags, asked = _scan_run(m, ['{"hands": "a pen", "phone": "no"}'], seconds=240.0)
    assert flags == [] and 2 <= len(asked) <= 5


def test_the_vision_model_is_not_asked_outside_a_class():
    m = module()
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: None)
    flags, asked = _scan_run(m, ['{"phone": "yes"}'])
    assert flags == [] and asked == []


def test_the_crop_shows_only_the_person():
    from parallax.modules.anomaly.classroom import person_only

    img = np.full((100, 100, 3), 255, np.uint8)
    c = person_only(img, [40, 40, 60, 60], pad=0.5)
    assert c.shape[:2] == (40, 40)
    assert (c[0, 0] == 127).all() and (c[20, 20] == 255).all()


def test_a_phone_counts_only_when_the_model_can_see_the_hands_and_the_phone():
    from parallax.modules.anomaly.classroom import parse_phone

    assert parse_phone('{"hands_visible": "yes", "phone_seen": "yes", "where": "hand"}') == "yes"
    assert parse_phone('{"hands_visible": "no", "phone_seen": "yes", "where": "hand"}') == "no"
    assert parse_phone('{"hands_visible": "yes", "phone_seen": "no", "where": "none"}') == "no"
    assert parse_phone('{"phone": "yes"}') == "yes", "the older answer form is still read"


def test_a_small_box_or_one_cut_by_the_frame_edge_is_not_asked_about():
    from parallax.modules.anomaly.classroom import phone_box_ok

    shape = (1520, 2688, 3)
    assert phone_box_ok([500, 200, 600, 400], shape)
    assert not phone_box_ok([2631, 313, 2687.9, 700], shape), "a sliver at the right edge"
    assert not phone_box_ok([0, 300, 120, 600], shape), "cut by the left edge"
    assert not phone_box_ok([500, 200, 530, 400], shape), "too narrow to show a phone"


def test_looks_of_people_who_left_do_not_block_later_looks():
    # Six finished looks belong to tracks that are no longer in view. They must not count as
    # waiting for the model, or no one else would ever be looked at again.
    m = module(phone_max_inflight=6)
    m.timetable = SimpleNamespace(session_for_camera=lambda cam, ts: Slot())
    for j in range(6):
        m.phone_scans[("cam", 900 + j)] = (_done('{"phone": "no"}'), 0.0)
    flags, asked = _scan_run(m, ['{"hands_visible": "yes", "phone_seen": "no"}'], seconds=120.0)
    assert len(asked) >= 1
    assert all(k[1] < 900 for k in m.phone_scans), "the stale looks were swept"
