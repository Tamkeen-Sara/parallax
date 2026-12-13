"""Shared store for records and vectors.

Records (tracklets, identities, events, cases, activity summaries, corrections, evaluation
runs) are kept as JSON documents with a few indexed columns, which keeps the schema stable
while the prototype evolves. Vectors live in a separate table.

Two backends run the same code. SQLite is the default for tests and quick runs, and vectors are
searched exactly with NumPy there. PostgreSQL with pgvector (``store.url`` starting with
``postgresql://``) is the production store, and vectors are ranked by cosine distance in the
database. The schema is managed by Alembic (``parallax/core/migrations``): every ``Store``
upgrades its database to the newest revision when it opens it.

Every row belongs to a site (``site_id``), and ids are unique per site, so several sites can share
one database without seeing each other: a ``Store`` only ever reads and writes the rows of its own
site. Accounts are the exception. They belong to no site (``site_id`` is ``*``) and live in the
``accounts`` store, which is the store itself unless several sites are served together, when every
site reads accounts from the first site's store. A database written before sites existed is
migrated the first time it is opened: its rows are given the site of the store that opened it.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from sqlalchemy import (
    Column,
    Float,
    Index,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    and_,
    create_engine,
    delete,
    inspect,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

metadata = MetaData()

# Text columns carry no length limit (migration 0004): SQLite never enforced one, and ids such as
# annotation item ids are longer than the first schema allowed.

# Kinds that belong to no site: accounts and what signing in needs.
GLOBAL_KINDS = frozenset({"user", "session", "auth_failure", "password_reset", "reset_request"})
GLOBAL_SITE = "*"

docs = Table(
    "docs",
    metadata,
    Column("site_id", String, primary_key=True),
    Column("kind", String, primary_key=True),
    Column("id", String, primary_key=True),
    Column("camera_id", String, nullable=True),
    Column("ts", Float, nullable=True),
    Column("global_id", String, nullable=True),
    Column("status", String, nullable=True),
    Column("updated_at", Float, nullable=False),
    Column("doc", Text, nullable=False),
)
Index("ix_docs_site_kind_ts", docs.c.site_id, docs.c.kind, docs.c.ts)
Index("ix_docs_site_kind_gid", docs.c.site_id, docs.c.kind, docs.c.global_id)
Index("ix_docs_site_kind_cam", docs.c.site_id, docs.c.kind, docs.c.camera_id)

vectors = Table(
    "vectors",
    metadata,
    Column("site_id", String, primary_key=True),
    Column("collection", String, primary_key=True),
    Column("key", String, primary_key=True),
    Column("owner", String, nullable=True),
    Column("camera_id", String, nullable=True),
    Column("ts", Float, nullable=True),
    Column("dim", Float, nullable=False),
    Column("vec", LargeBinary, nullable=False),
    Column("meta", Text, nullable=True),
)
Index("ix_vectors_site_collection_owner", vectors.c.site_id, vectors.c.collection, vectors.c.owner)


def _engine_url(url: str) -> str:
    """``postgresql://`` means the psycopg 3 driver, which the ``postgres`` extra installs."""
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    return url


def _vector_literal(v: np.ndarray) -> str:
    """A float32 vector in pgvector's text form; nine significant digits round trip exactly."""
    return "[" + ",".join(f"{x:.9g}" for x in v) + "]"


def _dump(obj: Any, site_id: str) -> str:
    """The document as JSON, with its site written into it when it is an object."""
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    if isinstance(obj, dict):
        obj = {**obj, "site_id": site_id}
    return json.dumps(obj, default=str)


def path_inside(folder: Path, name: str) -> Optional[Path]:
    """The path ``name`` inside ``folder``, or None when it points anywhere else.

    The text is checked before the disk is touched: on Windows, looking up a name such as
    ``\\\\host\\share`` would already make this machine contact that host. The resolved path is
    checked again afterwards, because a link inside the folder could still lead out of it."""
    root = os.path.abspath(folder)
    text = os.path.normpath(os.path.join(root, name))
    if "\0" in name or not Path(text).is_relative_to(root):
        return None
    p = Path(text).resolve()
    return p if p.is_relative_to(Path(root).resolve()) else None


class Store:
    def __init__(self, url: str = "sqlite:///runs/parallax.db", evidence_dir: str = "runs/evidence", site_id: str = "default"):
        if url.startswith("sqlite:///"):
            Path(url.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)
            self.engine = create_engine(url, connect_args={"check_same_thread": False}, future=True)
        else:
            self.engine = create_engine(_engine_url(url), future=True, pool_pre_ping=True)
        self.is_sqlite = self.engine.dialect.name == "sqlite"
        self.is_postgres = self.engine.dialect.name == "postgresql"
        if not site_id or site_id == GLOBAL_SITE:
            raise ValueError("a store needs a site id, and '*' is reserved for accounts")
        self.site_id = site_id
        self.accounts: "Store" = self
        self._lock = threading.RLock()
        self.migrated = self._upgrade()
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        # Per collection: keys, owners, vectors, metadata, and one matrix per vector size for search.
        self._vec_cache: dict[str, tuple[list[str], list[Optional[str]], list[np.ndarray], list[dict[str, Any]], dict[int, tuple[np.ndarray, np.ndarray]]]] = {}

    def _upgrade(self) -> int:
        """Bring the database to the newest schema revision. A database made before migrations
        existed is stamped with the revision its tables match first. Returns the number of rows
        moved to a site by the site migration; 0 when there was nothing to move."""
        from parallax.core.migrations import HEAD

        with self._lock, self.engine.begin() as conn:
            if self.is_postgres:
                # Two processes opening one new database must not both run the migrations.
                conn.execute(text("SELECT pg_advisory_xact_lock(7340211)"))
            tables = set(inspect(conn).get_table_names())
            if "alembic_version" in tables and conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == HEAD:
                return 0
            from alembic import command
            from alembic.config import Config

            cfg = Config()
            cfg.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
            cfg.attributes.update(connection=conn, site_id=self.site_id, moved=0)
            if "alembic_version" not in tables and "docs" in tables:
                cols = {c["name"] for c in inspect(conn).get_columns("docs")}
                command.stamp(cfg, "0002" if "site_id" in cols else "0001")
            command.upgrade(cfg, "head")
            return int(cfg.attributes["moved"])

    def schema_revision(self) -> Optional[str]:
        """The Alembic revision the database is at."""
        with self.engine.connect() as conn:
            if "alembic_version" not in inspect(conn).get_table_names():
                return None
            return conn.execute(text("SELECT version_num FROM alembic_version")).scalar()

    def _upsert(self, conn: Any, table: Table, row: dict[str, Any], keys: list[str]) -> None:
        insert = sqlite_insert if self.is_sqlite else postgres_insert if self.is_postgres else None
        if insert is None:
            conn.execute(delete(table).where(and_(*[table.c[k] == row[k] for k in keys])))
            conn.execute(table.insert().values(**row))
            return
        stmt = insert(table).values(**row)
        conn.execute(stmt.on_conflict_do_update(index_elements=keys, set_={k: row[k] for k in row if k not in keys}))

    def _site(self, kind: str) -> str:
        return GLOBAL_SITE if kind in GLOBAL_KINDS else self.site_id

    def _shared(self, kind: str) -> bool:
        """Accounts kept in another site's store, when several sites are served together."""
        return kind in GLOBAL_KINDS and self.accounts is not self

    # Documents.
    def put(
        self,
        kind: str,
        id: str,
        doc: Any,
        camera_id: Optional[str] = None,
        ts: Optional[float] = None,
        global_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> None:
        if self._shared(kind):
            return self.accounts.put(kind, id, doc, camera_id, ts, global_id, status)
        site = self._site(kind)
        row = dict(
            site_id=site,
            kind=kind,
            id=id,
            camera_id=camera_id,
            ts=ts,
            global_id=global_id,
            status=status,
            updated_at=time.time(),
            doc=_dump(doc, site),
        )
        with self._lock, self.engine.begin() as conn:
            self._upsert(conn, docs, row, ["site_id", "kind", "id"])

    def get(self, kind: str, id: str) -> Optional[dict[str, Any]]:
        if self._shared(kind):
            return self.accounts.get(kind, id)
        with self.engine.connect() as conn:
            r = conn.execute(select(docs.c.doc).where(and_(docs.c.site_id == self._site(kind), docs.c.kind == kind, docs.c.id == id))).first()
        return json.loads(r[0]) if r else None

    def query(
        self,
        kind: str,
        camera_id: Optional[str] = None,
        global_id: Optional[str] = None,
        status: Optional[str] = None,
        ts_from: Optional[float] = None,
        ts_to: Optional[float] = None,
        limit: int = 500,
        newest_first: bool = True,
    ) -> list[dict[str, Any]]:
        if self._shared(kind):
            return self.accounts.query(kind, camera_id, global_id, status, ts_from, ts_to, limit, newest_first)
        conds = [docs.c.site_id == self._site(kind), docs.c.kind == kind]
        if camera_id is not None:
            conds.append(docs.c.camera_id == camera_id)
        if global_id is not None:
            conds.append(docs.c.global_id == global_id)
        if status is not None:
            conds.append(docs.c.status == status)
        if ts_from is not None:
            conds.append(docs.c.ts >= ts_from)
        if ts_to is not None:
            conds.append(docs.c.ts <= ts_to)
        # Documents without a time come last when newest first and first otherwise, on both backends.
        order = docs.c.ts.desc().nulls_last() if newest_first else docs.c.ts.asc().nulls_first()
        with self.engine.connect() as conn:
            rows = conn.execute(select(docs.c.doc).where(and_(*conds)).order_by(order).limit(limit)).all()
        return [json.loads(r[0]) for r in rows]

    def count(self, kind: str) -> int:
        if self._shared(kind):
            return self.accounts.count(kind)
        with self.engine.connect() as conn:
            return len(conn.execute(select(docs.c.id).where(and_(docs.c.site_id == self._site(kind), docs.c.kind == kind))).all())

    def delete(self, kind: str, id: str) -> None:
        if self._shared(kind):
            return self.accounts.delete(kind, id)
        with self._lock, self.engine.begin() as conn:
            conn.execute(delete(docs).where(and_(docs.c.site_id == self._site(kind), docs.c.kind == kind, docs.c.id == id)))

    def delete_kind(self, kind: str) -> None:
        if self._shared(kind):
            return self.accounts.delete_kind(kind)
        with self._lock, self.engine.begin() as conn:
            conn.execute(delete(docs).where(and_(docs.c.site_id == self._site(kind), docs.c.kind == kind)))

    # Vectors.
    def add_vector(
        self,
        collection: str,
        key: str,
        vec: np.ndarray,
        owner: Optional[str] = None,
        camera_id: Optional[str] = None,
        ts: Optional[float] = None,
        meta: Optional[dict[str, Any]] = None,
    ) -> None:
        v = np.asarray(vec, dtype=np.float32).ravel()
        row = dict(
            site_id=self.site_id,
            collection=collection,
            key=key,
            owner=owner,
            camera_id=camera_id,
            ts=ts,
            dim=float(v.shape[0]),
            vec=v.tobytes(),
            meta=json.dumps(meta or {}, default=str),
        )
        with self._lock, self.engine.begin() as conn:
            self._upsert(conn, vectors, row, ["site_id", "collection", "key"])
            if self.is_postgres:
                conn.execute(text("UPDATE vectors SET embedding = CAST(:e AS vector) WHERE site_id = :s AND collection = :c AND key = :k"),
                             {"e": _vector_literal(v), "s": self.site_id, "c": collection, "k": key})
            self._vec_cache.pop(collection, None)

    def _load_collection(self, collection: str):
        with self._lock:
            if collection in self._vec_cache:
                return self._vec_cache[collection]
            with self.engine.connect() as conn:
                rows = conn.execute(
                    select(vectors.c.key, vectors.c.owner, vectors.c.vec, vectors.c.meta).where(and_(vectors.c.site_id == self.site_id, vectors.c.collection == collection))
                ).all()
            keys = [r[0] for r in rows]
            owners = [r[1] for r in rows]
            vecs = [np.frombuffer(r[2], dtype=np.float32) for r in rows]
            metas = [json.loads(r[3] or "{}") for r in rows]
            self._vec_cache[collection] = (keys, owners, vecs, metas, {})
            return self._vec_cache[collection]

    def _matrix(self, collection: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
        """Row numbers and stacked vectors of one size in a collection."""
        with self._lock:
            _, _, vecs, _, by_dim = self._load_collection(collection)
            if dim not in by_dim:
                idx = np.array([i for i, v in enumerate(vecs) if v.shape[0] == dim], dtype=int)
                by_dim[dim] = (idx, np.stack([vecs[i] for i in idx]) if idx.size else np.zeros((0, dim), np.float32))
            return by_dim[dim]

    def search(
        self, collection: str, query: np.ndarray, k: int = 10, owners: Optional[Iterable[str]] = None
    ) -> list[dict[str, Any]]:
        """The ``k`` vectors of a collection most similar to ``query`` by cosine similarity, best
        first, optionally only those whose owner is in ``owners``. Vectors of another size never match."""
        if self.is_postgres:
            return self._search_pgvector(collection, query, k, owners)
        keys, own, _, metas, _ = self._load_collection(collection)
        q = np.asarray(query, dtype=np.float32).ravel()
        rows, mat = self._matrix(collection, int(q.shape[0]))
        if rows.size == 0:
            return []
        q = q / (np.linalg.norm(q) + 1e-8)
        sims = mat @ q / (np.linalg.norm(mat, axis=1) + 1e-8)
        pos = np.arange(rows.size)
        if owners is not None:
            allowed = set(owners)
            pos = np.array([j for j in pos if own[rows[j]] in allowed], dtype=int)
            if pos.size == 0:
                return []
        # Ties are broken by key, as in the database search.
        names = np.array([keys[rows[j]] for j in pos])
        order = pos[np.lexsort((names, -sims[pos]))][:k]
        return [{"key": keys[rows[j]], "owner": own[rows[j]], "score": float(sims[j]), "meta": metas[rows[j]]} for j in order]

    def _search_pgvector(self, collection: str, query: np.ndarray, k: int, owners: Optional[Iterable[str]]) -> list[dict[str, Any]]:
        q = np.asarray(query, dtype=np.float32).ravel()
        params: dict[str, Any] = {"q": _vector_literal(q), "s": self.site_id, "c": collection, "d": int(q.shape[0]), "k": int(k)}
        where = "site_id = :s AND collection = :c AND embedding IS NOT NULL AND vector_dims(embedding) = :d"
        if owners is not None:
            params["owners"] = list(owners)
            if not params["owners"]:
                return []
            where += " AND owner = ANY(:owners)"
        sql = text(f"SELECT key, owner, meta, 1 - (embedding <=> CAST(:q AS vector)) AS score FROM vectors WHERE {where} "
                   "ORDER BY embedding <=> CAST(:q AS vector), key LIMIT :k")
        with self.engine.connect() as conn:
            rows = conn.execute(sql, params).all()
        # A zero vector has no direction; NumPy scores it 0 and so does this.
        return [{"key": r[0], "owner": r[1], "score": float(r[3]) if r[3] == r[3] and r[3] is not None else 0.0, "meta": json.loads(r[2] or "{}")} for r in rows]

    def vectors(self, collection: str) -> dict[str, np.ndarray]:
        """Every vector of a collection by key."""
        keys, _, vecs, _, _ = self._load_collection(collection)
        return {k: vecs[i].copy() for i, k in enumerate(keys)}

    def get_vector(self, collection: str, key: str) -> Optional[np.ndarray]:
        with self.engine.connect() as conn:
            r = conn.execute(select(vectors.c.vec).where(and_(vectors.c.site_id == self.site_id, vectors.c.collection == collection, vectors.c.key == key))).first()
        return np.frombuffer(r[0], dtype=np.float32).copy() if r else None

    # Evidence images.
    def evidence_path(self, ref: str) -> Path:
        p = path_inside(self.evidence_dir, ref)
        if p is None:
            raise ValueError("evidence reference escapes the evidence directory")
        return p

    def save_image(self, ref: str, image_bgr: np.ndarray, quality: int = 85) -> str:
        import cv2

        p = self.evidence_path(ref)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return ref

    def reset(self, include_accounts: bool = False) -> None:
        """Delete this site's documents and vectors. Other sites in the same database are not
        touched, and accounts are kept unless ``include_accounts``."""
        with self._lock, self.engine.begin() as conn:
            conn.execute(delete(docs).where(docs.c.site_id == self.site_id))
            conn.execute(delete(vectors).where(vectors.c.site_id == self.site_id))
            if include_accounts and self.accounts is self:
                conn.execute(delete(docs).where(docs.c.site_id == GLOBAL_SITE))
        self._vec_cache.clear()
