"""The page audit's route list and placeholder check (the browser run itself needs a live server)."""

from scripts.ui_audit import app_routes, fill, missing_purpose, placeholders


def test_every_declared_route_is_audited_except_sign_in_pages():
    routes = app_routes()
    assert "/admin/audit" in routes and "/investigate/people/:gid/replay" in routes and "/profile/notifications" in routes
    assert not {"*", "/signin", "/signup"} & set(routes)


def test_detail_routes_take_real_ids_or_are_skipped():
    ids = {"gid": "P3", "case": "case-1", "event": None, "camera": "G340", "run": "r1"}
    assert fill("/investigate/people/:gid/replay", ids) == "/investigate/people/P3/replay"
    assert fill("/investigate/cases/:id", ids) == "/investigate/cases/case-1"
    assert fill("/monitor/cameras/:id", ids) == "/monitor/cameras/G340"
    assert fill("/investigate/events/:id", ids) is None


def test_placeholder_words_are_found_but_not_inside_other_words():
    assert len(placeholders("Score: None\nOwner: null")) == 2
    assert placeholders("Nonetheless the annulled n/annotation") == []
    assert placeholders("value NaN here")


def test_a_page_must_name_itself_and_say_what_it_is_for():
    assert missing_purpose("Events", "Every event the modules raised on this site, newest first.") is None
    assert missing_purpose(None, "anything") == "no page heading"
    assert "no sentence" in missing_purpose("Events", None)
    assert "no sentence" in missing_purpose("Events", "Newest first")


def test_the_committed_record_counts_pages_and_lists_every_finding():
    from scripts.ui_audit import results_doc

    report = {"site": "meva_a", "findings": 2, "roles": {
        "admin": {"pseudonym": "x", "ids": {"gid": "P17"}, "pages": [{"route": "/a", "refused": False, "findings": [{"kind": "api_error", "detail": "500"}]},
                                                                   {"route": "/b", "skipped": "none", "findings": []}]},
        "viewer": {"pseudonym": "y", "error": "sign in failed with 401"}}}
    doc = results_doc(report, "audit-1", "abc1234")
    assert doc["tables"][0]["rows"] == [["admin", 1, 0, 1, 1], ["viewer", 0, 0, 0, 1]]
    assert len(doc["tables"][1]["rows"]) == doc["findings"] == 2 and doc["run_id"] == "audit-1"
    assert "P17" not in str(doc)
