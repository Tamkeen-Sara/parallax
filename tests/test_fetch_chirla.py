"""CHIRLA download helpers, without the network: crop selection, safe local paths, Market export."""

import importlib.util
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_chirla", ROOT / "scripts" / "fetch_chirla.py")
fetch_chirla = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_chirla)

FILES = [
    "benchmark/reid/long_term/test/test_0/seq_000/imgs/camera_1_2023-06-02-11:14:25/1/frame_10.png",
    "benchmark/reid/long_term/test/test_0/seq_000/imgs/camera_1_2023-06-02-11:14:25/1/frame_20.png",
    "benchmark/reid/long_term/test/test_0/seq_004/imgs/camera_1_2023-06-08-12:29:08/1/frame_30.png",
    "benchmark/reid/long_term/test/test_0/seq_000/imgs/camera_1_2023-06-02-11:14:25/2/frame_40.png",
    "benchmark/reid/short_term/test/test_0/seq_000/imgs/camera_1_2023-06-02-11:14:25/1/frame_50.png",
]


class FakeFS:
    def __init__(self):
        self.opened = []

    def open(self, path, mode):
        self.opened.append(path)
        return io.BytesIO(b"PNGDATA")


def test_selects_only_identities_seen_in_two_sessions_of_the_scenario():
    crops = fetch_chirla.select_crops(FILES, "long_term", max_ids=20, per_session=3, min_sessions=2)
    assert {c[1] for c in crops} == {1}
    assert sorted(c[3] for c in crops) == [10, 20, 30]


def test_local_copies_have_no_colons_and_are_fetched_once(tmp_path):
    fs = FakeFS()
    p = fetch_chirla.fetch_file(fs, FILES[0], tmp_path)
    assert ":" not in str(p.relative_to(tmp_path))
    assert p.read_bytes() == b"PNGDATA"
    assert fs.opened == [f"datasets/{fetch_chirla.REPO}/{FILES[0]}"]
    fetch_chirla.fetch_file(fs, FILES[0], tmp_path)
    assert len(fs.opened) == 1


def test_market_export_uses_sessions_as_cameras(tmp_path):
    crops = fetch_chirla.select_crops(FILES, "long_term", 20, 3, 2)
    fs = FakeFS()
    local = {c[0]: fetch_chirla.fetch_file(fs, c[0], tmp_path) for c in crops}
    nq, ng = fetch_chirla.export_market(crops, local, tmp_path)
    assert (nq, ng) == (1, 3)
    query = [f.name for f in (tmp_path / "reid_market_format" / "query").iterdir()]
    assert query == ["0001_c2s1_000030_00.png"]
