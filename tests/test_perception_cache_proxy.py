"""Phase A D2: a cache with display proxies and extra channels replays without the original videos."""

from datetime import datetime, timedelta

import cv2
import numpy as np

from parallax.core.config import PerceptionConfig, Settings
from parallax.core.schemas import Camera
from parallax.perception.cache import CachedEmbedder, CachedPerception, PerceptionCache, build_cache
from parallax.perception.channels import pack
from parallax.perception.pipeline import Perception
from parallax.perception.video import Feed, group_sessions

FPS = 30
SAMPLE = 5


def _recording(path, n=60, w=320, h=240):
    """A person walking across a frame; ground truth boxes in a sidecar."""
    import json

    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    frames = {}
    for i in range(n):
        img = np.full((h, w, 3), 50, np.uint8)
        x = 20 + 3 * i
        cv2.rectangle(img, (x, 40), (x + 50, 220), (0, 0, 220), -1)
        vw.write(img)
        frames[str(i)] = [{"id": "P1", "bbox": [float(x), 40.0, float(x + 50), 220.0]}]
    vw.release()
    path.with_suffix(".json").write_text(json.dumps({"frames": frames, "objects": []}))
    return path


def _cam(path, start):
    return Camera(camera_id="G1", name="G1", source=str(path), start_time=start)


class CountingChannel:
    """A channel that returns a fixed vector, to check the cadence and the packing."""

    name = "probe"
    model = "probe-1"

    def __init__(self, every_s):
        self.every_s = every_s
        self.calls = 0

    def __call__(self, image, boxes):
        self.calls += len(boxes)
        return [{"vec": np.ones(4, np.float32) / 2} for _ in boxes]


def test_sessions_split_at_gaps_and_keep_site_order(tmp_path):
    t = datetime(2018, 3, 7, 11, 0)
    a = _recording(tmp_path / "a.mp4", n=30)  # one second
    b = _recording(tmp_path / "b.mp4", n=30)
    c = _recording(tmp_path / "c.mp4", n=30)
    cams = [_cam(c, t + timedelta(hours=5)), _cam(b, t + timedelta(seconds=30)), _cam(a, t)]
    sessions = group_sessions(cams, SAMPLE, gap_s=120)
    # a and b are 29 s apart, c five hours later: two sessions; inside one the site order holds.
    assert [[x.source for x in s] for s in sessions] == [[str(b), str(a)], [str(c)]]
    assert len(group_sessions(cams, SAMPLE, gap_s=10 * 3600)) == 1


def test_proxy_cache_replays_in_original_coordinates(tmp_path):
    src = _recording(tmp_path / "2018-03-07.11-00-00.11-05-00.bus.G1.mp4")
    start = datetime(2018, 3, 7, 11)
    perception = PerceptionConfig(detector="sidecar", pose="none", sample_fps=SAMPLE, min_person_height=20)
    settings = Settings(site="t", cameras=[_cam(src, start)], perception=perception)
    probe = CountingChannel(every_s=1.0)
    path = build_cache(settings, tmp_path / "cache.pkl", log_every=0, proxy_dir=tmp_path / "proxy", proxy_width=160, channels=[probe])

    cache = PerceptionCache(path)
    meta = cache.meta["proxies"][src.stem]
    assert meta["frame_size"] == [320, 240] and meta["proxy_size"] == [160, 120]
    assert meta["fps"] == SAMPLE and meta["frames"] == 60 // (FPS // SAMPLE)
    assert cache.meta["channels"] == {"probe": {"model": "probe-1", "every_s": 1.0}}
    # Two seconds of footage, one person, one look per second.
    assert probe.calls == 2

    # The laptop has only the proxy: it decodes at the original size and meets every cached frame.
    proxy = Camera(camera_id="G1", name="G1", source=str(tmp_path / "proxy" / meta["file"]), start_time=start, frame_size=(320, 240))
    feed = Feed(proxy, SAMPLE)
    cached = CachedPerception(cache)
    live = Perception(perception)
    original = Feed(_cam(src, start), SAMPLE)
    seen = seen_people = 0
    while (fr := feed.read()) is not None:
        assert fr.image.shape[:2] == (240, 320)
        res = cached(fr)
        # The boxes are the ones perception found on the full size original (the tracker confirms
        # a person after a couple of frames, on both sides alike).
        truth = live(original.read()).persons
        assert [o.bbox for o in res.persons] == [o.bbox for o in truth]
        assert all(o.frame_idx == fr.frame_idx for o in res.persons)
        seen_people = seen_people + len(res.persons)
        assert cache.current_frame["src_frame_idx"] == (fr.frame_idx + 1) * (FPS // SAMPLE) - 1
        assert CachedEmbedder(cache).embed([None] * len(res.persons)).shape[0] == len(res.persons)
        seen += 1
    assert seen == meta["frames"] and cached.misses == 0 and seen_people >= seen - 3
    looks = [f["channels"]["probe"] for s in cache.sessions for f in s if "channels" in f]
    assert len(looks) == 2 and looks[0]["rows"] == [0] and looks[0]["vecs"].dtype == np.float16


def test_pack_keeps_only_people_with_a_record():
    recs = [None, {"vec": np.ones(3), "bbox": [1, 2, 3, 4], "score": 0.9}, None]
    packed = pack(recs, [0, 2, 5])
    assert packed["rows"] == [2] and packed["boxes"] == [[1, 2, 3, 4]] and packed["scores"] == [0.9]
    assert pack([None], [0]) is None


def test_siglip_features_from_either_transformers_output():
    import torch

    from parallax.perception.channels import image_features

    t = torch.ones(2, 3)

    class Output:
        pooler_output = t

    assert image_features(t).shape == (2, 3) and image_features(Output()).shape == (2, 3)


def test_caches_of_separate_days_merge_into_one(tmp_path):
    import pickle

    import pytest

    from parallax.perception.cache import merge_caches

    def cache(name, stem, ts, **meta):
        base = {"site": "meva_a", "detector": "rfdetr", "pose": "rtmpose", "sample_fps": 5.0, "embedder": "e", "appearance": "v1",
                "utc_offset_s": 0.0, "channels": {}, "frames": 2, "seconds": 10.0, "proxies": {stem: {"file": f"{stem}.mp4"}}}
        p = tmp_path / name
        p.write_bytes(pickle.dumps({"meta": {**base, **meta}, "sessions": [[{"camera_id": "G1", "ts": ts}, {"camera_id": "G1", "ts": ts + 1}]]}))
        return p

    day2, day1 = cache("b.pkl", "rec-b", 2000.0), cache("a.pkl", "rec-a", 1000.0)
    meta = merge_caches([day2, day1], tmp_path / "m.pkl")
    merged = PerceptionCache(tmp_path / "m.pkl")
    assert meta["frames"] == 4 and set(meta["proxies"]) == {"rec-a", "rec-b"}
    assert [s[0]["ts"] for s in merged.sessions] == [1000.0, 2000.0], "sessions in time order"
    with pytest.raises(ValueError, match="share recordings"):
        merge_caches([day1, day1], tmp_path / "x.pkl")
    with pytest.raises(ValueError, match="appearance"):
        merge_caches([day1, cache("c.pkl", "rec-c", 3000.0, appearance="v2")], tmp_path / "y.pkl")


def test_calibration_takes_every_session_of_the_first_day():
    from datetime import datetime

    from parallax.core.schemas import Camera
    from parallax.demo.run import _first_days

    def cam(day: int, hour: int) -> Camera:
        return Camera(camera_id="c", name="c", source="x.mp4", start_time=datetime(2018, 3, day, hour))

    sessions = [[cam(7, 9)], [cam(7, 13)], [cam(11, 9)]]
    assert _first_days(sessions, 1) == sessions[:2]
    assert _first_days(sessions, 2) == sessions
    assert _first_days([[Camera(camera_id="c", name="c", source="x.mp4")]] * 2, 1) == [[Camera(camera_id="c", name="c", source="x.mp4")]]
