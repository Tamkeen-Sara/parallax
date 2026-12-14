"""CHIRLA site preparation: file names to cameras and times, annotations to sidecar ground truth."""

import importlib.util
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chirla_site", ROOT / "scripts" / "chirla_site.py")
chirla_site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chirla_site)


def test_file_name_gives_camera_and_start_time():
    cam, start = chirla_site.parse_name("videos/seq_002/camera_3_2023-06-02-12:09:07.avi")
    assert cam == 3
    assert start == datetime(2023, 6, 2, 12, 9, 7)


def test_annotation_keys_shift_to_zero_based_video_frames():
    ann = {"1": [{"id": 9, "BboxP": [363, 50, 436, 206]}], "2": [], "3": [{"id": 19, "BboxP": [1, 2, 3, 4]}]}
    sc = chirla_site.convert_annotations(ann, "cam01", datetime(2023, 6, 2, 12, 9, 7), 30.0)
    assert sc["frames"] == {
        "0": [{"id": "C09", "bbox": [363.0, 50.0, 436.0, 206.0]}],
        "2": [{"id": "C19", "bbox": [1.0, 2.0, 3.0, 4.0]}],
    }
    assert sc["start_time"] == "2023-06-02T12:09:07"


def test_site_config_loads_as_settings(tmp_path):
    from parallax.core.config import load_settings
    import yaml

    rec = [{"camera_id": "cam01", "name": "CHIRLA camera 1", "location": "Office", "site": "chirla_b", "source": "x.avi", "start_time": "2023-06-02T12:09:07"}]
    p = tmp_path / "chirla.yaml"
    p.write_text(yaml.safe_dump(chirla_site.site_config(rec, "sidecar", "sidecar")))
    s = load_settings(p)
    assert s.site == "chirla_b" and s.site_id == "chirla_b" and s.cameras[0].site == "chirla_b"
    # Naive start times in a site file are read on the site clock (Settings.timezone).
    assert s.cameras[0].start_time.replace(tzinfo=None) == datetime(2023, 6, 2, 12, 9, 7)
    assert s.cameras[0].start_time.tzinfo is not None
    assert s.perception.detector == "sidecar"
