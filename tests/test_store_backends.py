"""The store schema is managed by Alembic, and both backends behave the same.

Every test here runs on SQLite by default and on PostgreSQL with pgvector when
``PARALLAX_TEST_POSTGRES_URL`` is set (see ``conftest.py``). Tests marked ``postgres`` check what
only PostgreSQL has: the pgvector column and the search that uses it.
"""

from __future__ import annotations

import numpy as np
import pytest
from sqlalchemy import create_engine, inspect, text

from parallax.core.migrations import HEAD
from parallax.core.store import Store, metadata


def _store(tmp_path, site="a", name="s.db") -> Store:
    return Store(f"sqlite:///{(tmp_path / name).as_posix()}", str(tmp_path / "ev"), site_id=site)


def _shape(engine) -> dict:
    insp = inspect(engine)
    out = {}
    for t in ("docs", "vectors"):
        out[t] = {
            "columns": sorted(c["name"] for c in insp.get_columns(t) if c["name"] != "embedding"),
            "primary_key": sorted(insp.get_pk_constraint(t)["constrained_columns"]),
            "indexes": sorted((i["name"], tuple(i["column_names"])) for i in insp.get_indexes(t)),
        }
    return out


def test_a_new_database_is_at_the_newest_revision(tmp_path):
    s = _store(tmp_path)
    assert s.schema_revision() == HEAD
    assert s.migrated == 0


def test_the_migrations_build_exactly_the_tables_the_store_uses(tmp_path):
    """The table definitions in store.py and the Alembic revisions describe the same schema."""
    s = _store(tmp_path)
    by_migrations = _shape(s.engine)
    expected = {
        t.name: {
            "columns": sorted(c.name for c in t.columns),
            "primary_key": sorted(c.name for c in t.primary_key.columns),
            "indexes": sorted((i.name, tuple(c.name for c in i.columns)) for i in t.indexes),
        }
        for t in metadata.sorted_tables
    }
    assert by_migrations == expected


def test_a_database_made_before_migrations_is_stamped_and_kept(raw_store_url, tmp_path):
    """A store written by the version before Alembic (tables made directly, no version table) is
    recognised, stamped, upgraded, and keeps every row."""
    engine = create_engine(raw_store_url.replace("postgresql://", "postgresql+psycopg://"))
    metadata.create_all(engine)
    with engine.begin() as c:
        c.execute(text("INSERT INTO docs (site_id, kind, id, ts, updated_at, doc) VALUES ('a', 'event', 'ev-1', 5, 1, '{\"event_id\": \"ev-1\", \"site_id\": \"a\"}')"))
        c.execute(metadata.tables["vectors"].insert().values(site_id="a", collection="c", key="k1", owner="o", dim=3.0,
                                                               vec=np.array([1, 0, 0], np.float32).tobytes(), meta="{}"))
    engine.dispose()
    s = Store(raw_store_url, str(tmp_path / "ev"), site_id="a")
    assert s.schema_revision() == HEAD
    assert s.get("event", "ev-1")["event_id"] == "ev-1"
    hits = s.search("c", np.array([1, 0, 0], np.float32), k=1)
    assert [h["key"] for h in hits] == ["k1"]
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-6)


def test_search_ranks_by_cosine_similarity_and_filters(tmp_path):
    rng = np.random.default_rng(0)
    s = _store(tmp_path)
    vecs = {f"k{i}": rng.normal(size=16).astype(np.float32) for i in range(40)}
    for i, (k, v) in enumerate(vecs.items()):
        s.add_vector("reid_tracklet", k, v, owner=f"P{i % 4}", meta={"i": i})
    s.add_vector("reid_tracklet", "short", np.ones(8, np.float32), owner="P0")
    q = rng.normal(size=16).astype(np.float32)
    want = sorted(vecs, key=lambda k: -float(vecs[k] @ q / (np.linalg.norm(vecs[k]) * np.linalg.norm(q))))
    hits = s.search("reid_tracklet", q, k=5)
    assert [h["key"] for h in hits] == want[:5]
    for h in hits:
        v = vecs[h["key"]]
        assert h["score"] == pytest.approx(float(v @ q / (np.linalg.norm(v) * np.linalg.norm(q))), abs=1e-5)
        assert h["meta"]["i"] == int(h["key"][1:])
    only = s.search("reid_tracklet", q, k=50, owners=["P1"])
    assert only and all(h["owner"] == "P1" for h in only)
    assert s.search("reid_tracklet", q, k=5, owners=[]) == []
    assert [h["key"] for h in s.search("reid_tracklet", np.ones(8, np.float32), k=5)] == ["short"], "vectors of another size never match"
    assert s.search("nothing_here", q) == []


def test_search_sees_only_its_own_site(tmp_path):
    a, b = _store(tmp_path, "a"), _store(tmp_path, "b")
    a.add_vector("c", "x", np.array([1, 0], np.float32))
    b.add_vector("c", "y", np.array([1, 0], np.float32))
    assert [h["key"] for h in a.search("c", np.array([1, 0], np.float32))] == ["x"]
    assert [h["key"] for h in b.search("c", np.array([1, 0], np.float32))] == ["y"]


def test_replacing_a_vector_replaces_its_search_entry(tmp_path):
    s = _store(tmp_path)
    s.add_vector("c", "x", np.array([1, 0], np.float32))
    s.add_vector("c", "x", np.array([0, 1], np.float32))
    hits = s.search("c", np.array([0, 1], np.float32))
    assert len(hits) == 1 and hits[0]["score"] == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_array_equal(s.get_vector("c", "x"), np.array([0, 1], np.float32))


def test_documents_without_a_time_sort_the_same_way_on_both_backends(tmp_path):
    s = _store(tmp_path)
    s.put("note", "late", {"n": "late"}, ts=20)
    s.put("note", "none", {"n": "none"})
    s.put("note", "early", {"n": "early"}, ts=10)
    assert [d["n"] for d in s.query("note")] == ["late", "early", "none"]
    assert [d["n"] for d in s.query("note", newest_first=False)] == ["none", "early", "late"]


@pytest.mark.postgres
def test_postgres_keeps_vectors_in_a_pgvector_column(tmp_path):
    s = _store(tmp_path)
    assert s.is_postgres
    s.add_vector("c", "x", np.array([0.25, -1.5, 3.0], np.float32))
    with s.engine.connect() as c:
        dims, text_form = c.execute(text("SELECT vector_dims(embedding), embedding::text FROM vectors WHERE key = 'x'")).one()
        plan = "\n".join(r[0] for r in c.execute(text("EXPLAIN SELECT key FROM vectors ORDER BY embedding <=> '[1,0,0]'::vector LIMIT 1")).all())
    assert dims == 3 and text_form == "[0.25,-1.5,3]"
    assert "Sort" in plan or "Index" in plan


@pytest.mark.postgres
def test_postgres_store_from_before_pgvector_gets_the_column_filled(raw_store_url, tmp_path):
    """A PostgreSQL store at revision 0002 (sites, no pgvector) is upgraded and its stored vectors
    become searchable in the database."""
    from alembic import command
    from alembic.config import Config
    from pathlib import Path

    import parallax.core.store as store_mod

    engine = create_engine(raw_store_url.replace("postgresql://", "postgresql+psycopg://"))
    with engine.begin() as conn:
        cfg = Config()
        cfg.set_main_option("script_location", str(Path(store_mod.__file__).parent / "migrations"))
        cfg.attributes.update(connection=conn, site_id="a", moved=0)
        command.upgrade(cfg, "0002")
        conn.execute(metadata.tables["vectors"].insert().values(site_id="a", collection="c", key="old", owner=None, dim=2.0,
                                                                 vec=np.array([0, 1], np.float32).tobytes(), meta="{}"))
    engine.dispose()
    s = Store(raw_store_url, str(tmp_path / "ev"), site_id="a")
    assert s.schema_revision() == HEAD
    assert [h["key"] for h in s.search("c", np.array([0, 1], np.float32))] == ["old"]


@pytest.mark.sqlite_only
def test_db_commands_show_and_apply_the_revision(tmp_path):
    import yaml
    from typer.testing import CliRunner

    from parallax.cli.main import app

    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({"site_id": "cli_site", "strict_models": False, "cameras": [], "store": {
        "url": f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}", "evidence_dir": str(tmp_path / "ev"),
        "eventlog_path": str(tmp_path / "log.jsonl"), "artifacts_dir": str(tmp_path / "art")}}))
    before = CliRunner().invoke(app, ["db", "current", "--site", str(site)])
    assert before.exit_code == 0 and "no database yet" in before.output
    up = CliRunner().invoke(app, ["db", "upgrade", "--site", str(site)])
    assert up.exit_code == 0 and f"revision {HEAD}" in up.output
    after = CliRunner().invoke(app, ["db", "current", "--site", str(site)])
    assert f"revision {HEAD}" in after.output and "behind" not in after.output
