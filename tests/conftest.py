"""Shared test configuration: the store backend.

By default every test uses SQLite. Set ``PARALLAX_TEST_POSTGRES_URL`` (for example
``postgresql://parallax:parallax@localhost:5432/parallax`` with ``docker compose --profile postgres
up -d postgres``) and the whole suite runs on PostgreSQL with pgvector instead: every SQLite file a
test opens is mapped to its own PostgreSQL schema, so tests stay as isolated as they are with
files, and the schemas are dropped at the end of the session.

Markers:
- ``postgres``: the test needs PostgreSQL and is skipped without the variable;
- ``sqlite_only``: the test works on the SQLite file itself (a raw ``sqlite3`` connection, a file
  snapshot) and is skipped on PostgreSQL.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterator, Optional

import pytest

PG_ENV = "PARALLAX_TEST_POSTGRES_URL"
SCHEMA_PREFIX = "pt_"
_to_backend: dict[str, object] = {}


def postgres_url() -> Optional[str]:
    return os.environ.get(PG_ENV) or None


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "postgres: needs PostgreSQL with pgvector (set PARALLAX_TEST_POSTGRES_URL)")
    config.addinivalue_line("markers", "sqlite_only: works on the SQLite file itself, so it is skipped on PostgreSQL")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    pg = postgres_url()
    for item in items:
        if "postgres" in item.keywords and not pg:
            item.add_marker(pytest.mark.skip(reason=f"needs PostgreSQL: set {PG_ENV}"))
        if "sqlite_only" in item.keywords and pg:
            item.add_marker(pytest.mark.skip(reason="works on the SQLite file itself"))


def pytest_report_header(config: pytest.Config) -> str:
    return "store backend: " + ("PostgreSQL with pgvector" if postgres_url() else "SQLite")


@pytest.fixture(scope="session", autouse=True)
def _store_backend() -> Iterator[None]:
    """On PostgreSQL, send every SQLite store url to a schema of its own."""
    base = postgres_url()
    if not base:
        yield
        return
    from sqlalchemy import create_engine, text
    from sqlalchemy.pool import NullPool

    import parallax.core.store as store_mod
    from parallax.core.store import Store, _engine_url

    admin = create_engine(_engine_url(base), poolclass=NullPool, isolation_level="AUTOCOMMIT")

    def drop_test_schemas() -> None:
        with admin.connect() as c:
            for (name,) in c.execute(text("SELECT nspname FROM pg_namespace WHERE nspname LIKE :p"), {"p": SCHEMA_PREFIX + "%"}).all():
                c.execute(text(f'DROP SCHEMA "{name}" CASCADE'))

    with admin.connect() as c:
        # The extension lives in public, so dropping a test schema never drops the vector type.
        c.execute(text("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public"))
    drop_test_schemas()
    made: set[str] = set()

    def schema_url(sqlite_url: str) -> str:
        path = str(Path(sqlite_url[len("sqlite:///"):]).resolve()).lower()
        schema = SCHEMA_PREFIX + hashlib.sha1(path.encode()).hexdigest()[:16]
        if schema not in made:
            with admin.connect() as c:
                c.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
            made.add(schema)
        sep = "&" if "?" in base else "?"
        return f"{base}{sep}options=-csearch_path%3D{schema},public"

    original_init = Store.__init__
    original_create_engine = store_mod.create_engine

    def init(self, url: str = "sqlite:///runs/parallax.db", evidence_dir: str = "runs/evidence", site_id: str = "default") -> None:
        original_init(self, schema_url(url) if url.startswith("sqlite:///") else url, evidence_dir, site_id)

    def engine_without_pool(url, **kw):
        # Hundreds of short lived stores would otherwise hold pooled connections past the server limit.
        if str(url).startswith("postgresql"):
            kw.pop("pool_pre_ping", None)
            kw["poolclass"] = NullPool
        return original_create_engine(url, **kw)

    _to_backend["map"] = schema_url
    mp = pytest.MonkeyPatch()
    mp.setattr(Store, "__init__", init)
    mp.setattr(store_mod, "create_engine", engine_without_pool)
    try:
        yield
    finally:
        mp.undo()
        _to_backend.clear()
        drop_test_schemas()
        admin.dispose()


@pytest.fixture
def raw_store_url(tmp_path: Path) -> str:
    """A database url on the active backend that ``Store`` has not opened yet, for tests that build
    an old schema by hand before a store opens it."""
    url = f"sqlite:///{(tmp_path / 'raw.db').as_posix()}"
    mapper = _to_backend.get("map")
    return mapper(url) if mapper else url  # type: ignore[operator]
