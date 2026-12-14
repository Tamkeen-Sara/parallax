"""The site clock: naive times are read in the site's zone, never in the machine's."""

from datetime import datetime, timezone

import pytest

from parallax.core import sitetime
from parallax.core.config import Camera, Settings


@pytest.fixture(autouse=True)
def _restore_zone():
    before = sitetime.site_timezone_name()
    yield
    sitetime.set_site_timezone(before)


def test_a_naive_start_time_is_read_in_the_site_zone():
    s = Settings(site="t", timezone="Etc/GMT+4", cameras=[Camera(camera_id="c", name="c", source="x.mp4", start_time=datetime(2018, 3, 7, 10, 0))])
    # Etc/GMT+4 is four hours behind UTC, so 10:00 on the site clock is 14:00 UTC.
    assert s.cameras[0].start_time.timestamp() == datetime(2018, 3, 7, 14, 0, tzinfo=timezone.utc).timestamp()


def test_local_and_to_ts_round_trip_on_the_site_clock():
    sitetime.set_site_timezone("Asia/Karachi")
    ts = sitetime.to_ts(datetime(2026, 9, 1, 9, 0))
    assert ts == datetime(2026, 9, 1, 4, 0, tzinfo=timezone.utc).timestamp()
    assert sitetime.local(ts).hour == 9
    sitetime.set_site_timezone("Etc/GMT+4")
    assert sitetime.local(ts).hour == 0


def test_an_unknown_zone_is_refused():
    with pytest.raises(ValueError):
        Settings(site="t", timezone="Mars/Olympus")


def test_the_api_tells_the_web_app_the_site_zone(tmp_path):
    from fastapi.testclient import TestClient

    from parallax.api.app import create_app
    from parallax.core.context import Context

    s = Settings(site="t", timezone="Etc/GMT+4", strict_models=False, store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "ev"),
                                                      "eventlog_path": str(tmp_path / "log.jsonl"), "artifacts_dir": str(tmp_path / "art")})
    client = TestClient(create_app(Context.from_settings(s), start_live=False))
    assert client.get("/api/health").json()["timezone"] == "Etc/GMT+4"


def test_a_thread_bound_to_a_zone_keeps_it_while_another_uses_its_own():
    import threading

    from parallax.core import sitetime

    seen = {}

    def read(key):
        seen[key] = sitetime.local(0).hour

    threads = [threading.Thread(target=sitetime.in_zone(z, read), args=(z,)) for z in ("Etc/GMT+4", "Asia/Karachi")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {"Etc/GMT+4": 20, "Asia/Karachi": 5}
