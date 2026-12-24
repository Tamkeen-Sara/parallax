"""A perception cache serves exactly what live perception produced, frame by frame."""

import json
from datetime import datetime

import cv2
import numpy as np

from parallax.core.config import PerceptionConfig, Settings
from parallax.core.schemas import Camera
from parallax.perception.cache import CachedEmbedder, CachedPerception, build_cache, load_cache
from parallax.perception.pipeline import Perception
from parallax.perception.video import Feed

FPS = 10


def _recording(tmp_path):
    path = tmp_path / "cam01_20260901T090000.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (160, 120))
    frames = {}
    for i in range(30):
        img = np.full((120, 160, 3), 40, np.uint8)
        x = 10 + 3 * i
        cv2.rectangle(img, (x, 20), (x + 30, 110), (0, 0, 200), -1)
        w.write(img)
        frames[str(i)] = [{"id": "C01", "bbox": [float(x), 20.0, float(x + 30), 110.0]}]
    w.release()
    path.with_suffix(".json").write_text(json.dumps({"frames": frames, "objects": []}))
    return path


def test_cached_perception_matches_live_perception(tmp_path):
    src = _recording(tmp_path)
    perception = PerceptionConfig(detector="sidecar", pose="none", sample_fps=FPS, min_person_height=20)
    settings = Settings(site="t", cameras=[Camera(camera_id="cam01", name="Gate", source=str(src), start_time=datetime(2026, 9, 1, 9))], perception=perception)
    path = build_cache(settings, tmp_path / "cache.pkl", log_every=0)

    cache = load_cache(path)
    assert cache.meta["frames"] == 30 and cache.meta["embedder"] == "histogram"
    cached = CachedPerception(cache)
    embedder = CachedEmbedder(cache)
    live = Perception(perception)
    feed = Feed(settings.cameras[0], FPS)
    checked = 0
    while (fr := feed.read()) is not None:
        a, b = live(fr), cached(fr)
        assert [(o.local_track_id, o.bbox, o.gt_identity) for o in a.persons] == [(o.local_track_id, o.bbox, o.gt_identity) for o in b.persons]
        if b.persons:
            assert embedder.embed([None] * len(b.persons)).shape[0] == len(b.persons)
        checked += 1
    assert checked == 30 and cached.misses == 0


def test_cache_built_in_another_time_zone_still_matches(tmp_path):
    import pickle

    src = _recording(tmp_path)
    settings = Settings(site="t", cameras=[Camera(camera_id="cam01", name="Gate", source=str(src), start_time=datetime(2026, 9, 1, 9))], perception=PerceptionConfig(detector="sidecar", pose="none", sample_fps=FPS))
    path = build_cache(settings, tmp_path / "tz.pkl", log_every=0)
    # Rewrite it as if a machine five hours behind the site's clock had built it (Kaggle in UTC, site in UTC+5).
    data = pickle.load(open(path, "rb"))
    shift = 5 * 3600
    for s in data["sessions"]:
        for f in s:
            f["ts"] += shift
            for p in f["persons"]:
                p["ts"] += shift
    # Caches from before the site time zone stored the building machine's UTC offset and no zone.
    data["meta"].pop("timezone", None)
    data["meta"]["utc_offset_s"] = 5 * 3600 - shift  # the site is at UTC+5
    other = tmp_path / "tz_shifted.pkl"
    pickle.dump(data, open(other, "wb"))
    from parallax.perception.cache import PerceptionCache

    cached = CachedPerception(PerceptionCache(other))
    feed = Feed(settings.cameras[0], FPS)
    seen = 0
    for _ in range(5):  # the tracker confirms a track after a couple of frames
        fr = feed.read()
        res = cached(fr)
        seen += len(res.persons)
        assert all(o.ts == fr.ts for o in res.persons)
    assert cached.misses == 0 and seen > 0


def test_a_rebuilt_recording_whose_frame_times_drifted_still_matches(tmp_path):
    import pickle

    from parallax.perception.cache import PerceptionCache

    src = _recording(tmp_path)
    settings = Settings(site="t", cameras=[Camera(camera_id="cam01", name="Gate", source=str(src), start_time=datetime(2026, 9, 1, 9))], perception=PerceptionConfig(detector="sidecar", pose="none", sample_fps=FPS))
    data = pickle.load(open(build_cache(settings, tmp_path / "d.pkl", log_every=0), "rb"))
    # A recording concatenated again reports a slightly different frame rate, so each frame's time
    # drifts a little further from the cached one while its frame number stays the same.
    for s in data["sessions"]:
        for f in s:
            f["ts"] += 0.037 * (f["frame_idx"] + 1)
    drifted = tmp_path / "drifted.pkl"
    pickle.dump(data, open(drifted, "wb"))
    cached = CachedPerception(PerceptionCache(drifted))
    feed = Feed(settings.cameras[0], FPS)
    served = [len(cached(fr).persons) for fr in iter(feed.read, None)]
    assert cached.misses == 0 and len(served) == 30 and sum(served) > 0


def test_a_cache_with_fewer_frames_serves_the_nearest_one(tmp_path):
    import pickle

    from parallax.perception.cache import PerceptionCache

    src = _recording(tmp_path)
    settings = Settings(site="t", cameras=[Camera(camera_id="cam01", name="Gate", source=str(src), start_time=datetime(2026, 9, 1, 9))], perception=PerceptionConfig(detector="sidecar", pose="none", sample_fps=FPS))
    data = pickle.load(open(build_cache(settings, tmp_path / "h.pkl", log_every=0), "rb"))
    data["sessions"] = [[f for f in s if f["frame_idx"] % 2 == 0] for s in data["sessions"]]
    half = tmp_path / "half.pkl"
    pickle.dump(data, open(half, "wb"))
    cached = CachedPerception(PerceptionCache(half))
    feed = Feed(settings.cameras[0], FPS)
    for fr in iter(feed.read, None):
        cached(fr)
    assert cached.misses == 0


def test_unknown_frames_are_counted_as_misses(tmp_path):
    src = _recording(tmp_path)
    settings = Settings(site="t", cameras=[Camera(camera_id="cam01", name="Gate", source=str(src), start_time=datetime(2026, 9, 1, 9))], perception=PerceptionConfig(detector="sidecar", pose="none", sample_fps=FPS))
    cached = CachedPerception(load_cache(build_cache(settings, tmp_path / "c2.pkl", log_every=0)))
    other = Camera(camera_id="cam09", name="Other", source=str(src), start_time=datetime(2026, 9, 1, 9))
    fr = Feed(other, FPS).read()
    assert cached(fr).persons == [] and cached.misses == 1


def test_a_start_time_without_a_zone_is_read_on_the_site_clock(tmp_path):
    from zoneinfo import ZoneInfo

    from parallax.core import sitetime

    start = datetime(2026, 9, 1, 9)
    token = sitetime.bind("Etc/GMT+4")  # neither the laptop's zone nor the zone of the CI machine
    try:
        feed = Feed(Camera(camera_id="cam01", name="Gate", source=str(_recording(tmp_path)), start_time=start), FPS)
    finally:
        sitetime.unbind(token)
    assert feed.start_ts == start.replace(tzinfo=ZoneInfo("Etc/GMT+4")).timestamp()
