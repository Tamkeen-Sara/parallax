"""Shared store for records and vectors.

Records (tracklets, identities, events, cases, activity summaries, corrections, evaluation
runs) are kept as JSON documents with a few indexed columns, which keeps the schema stable
while the prototype evolves. Vectors live in a separate table and are searched exactly with
NumPy, which is fast enough at the scale of one campus prototype.

The default backend is SQLite. The same code runs on PostgreSQL by changing ``store.url``;
moving vector search to pgvector is a contained change in ``VectorTable.search``.
"""

from __future__ import annotations

import json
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
    select,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

metadata = MetaData()

docs = Table(
    "docs",
    metadata,
    Column("kind", String(32), primary_key=True),
    Column("id", String(96), primary_key=True),
    Column("camera_id", String(64), nullable=True),
    Column("ts", Float, nullable=True),
    Column("global_id", String(64), nullable=True),
    Column("status", String(32), nullable=True),
    Column("updated_at", Float, nullable=False),
    Column("doc", Text, nullable=False),
)
Index("ix_docs_kind_ts", docs.c.kind, docs.c.ts)
Index("ix_docs_kind_gid", docs.c.kind, docs.c.global_id)
Index("ix_docs_kind_cam", docs.c.kind, docs.c.camera_id)

vectors = Table(
    "vectors",
    metadata,
    Column("collection", String(48), primary_key=True),
    Column("key", String(128), primary_key=True),
    Column("owner", String(96), nullable=True),
    Column("camera_id", String(64), nullable=True),
    Column("ts", Float, nullable=True),
    Column("dim", Float, nullable=False),
    Column("vec", LargeBinary, nullable=False),
    Column("meta", Text, nullable=True),
)
Index("ix_vectors_collection_owner", vectors.c.collection, vectors.c.owner)


def _dump(obj: Any) -> str:
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, default=str)


class Store:
    def __init__(self, url: str = "sqlite:///runs/parallax.db", evidence_dir: str = "runs/evidence"):
        if url.startswith("sqlite:///"):
            Path(url.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)
            self.engine = create_engine(url, connect_args={"check_same_thread": False}, future=True)
        else:
            self.engine = create_engine(url, future=True, pool_pre_ping=True)
        self.is_sqlite = url.startswith("sqlite")
        metadata.create_all(self.engine)
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._vec_cache: dict[str, tuple[list[str], list[Optional[str]], np.ndarray, list[dict[str, Any]]]] = {}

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
        row = dict(
            kind=kind,
            id=id,
            camera_id=camera_id,
            ts=ts,
            global_id=global_id,
            status=status,
            updated_at=time.time(),
            doc=_dump(doc),
        )
        with self._lock, self.engine.begin() as conn:
            if self.is_sqlite:
                stmt = sqlite_insert(docs).values(**row)
                stmt = stmt.on_conflict_do_update(index_elements=["kind", "id"], set_={k: row[k] for k in row if k not in ("kind", "id")})
                conn.execute(stmt)
            else:
                conn.execute(delete(docs).where(and_(docs.c.kind == kind, docs.c.id == id)))
                conn.execute(docs.insert().values(**row))

    def get(self, kind: str, id: str) -> Optional[dict[str, Any]]:
        with self.engine.connect() as conn:
            r = conn.execute(select(docs.c.doc).where(and_(docs.c.kind == kind, docs.c.id == id))).first()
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
        conds = [docs.c.kind == kind]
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
        order = docs.c.ts.desc() if newest_first else docs.c.ts.asc()
        with self.engine.connect() as conn:
            rows = conn.execute(select(docs.c.doc).where(and_(*conds)).order_by(order).limit(limit)).all()
        return [json.loads(r[0]) for r in rows]

    def count(self, kind: str) -> int:
        with self.engine.connect() as conn:
            return len(conn.execute(select(docs.c.id).where(docs.c.kind == kind)).all())

    def delete(self, kind: str, id: str) -> None:
        with self._lock, self.engine.begin() as conn:
            conn.execute(delete(docs).where(and_(docs.c.kind == kind, docs.c.id == id)))

    def delete_kind(self, kind: str) -> None:
        with self._lock, self.engine.begin() as conn:
            conn.execute(delete(docs).where(docs.c.kind == kind))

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
            if self.is_sqlite:
                stmt = sqlite_insert(vectors).values(**row)
                stmt = stmt.on_conflict_do_update(index_elements=["collection", "key"], set_={k: row[k] for k in row if k not in ("collection", "key")})
                conn.execute(stmt)
            else:
                conn.execute(delete(vectors).where(and_(vectors.c.collection == collection, vectors.c.key == key)))
                conn.execute(vectors.insert().values(**row))
            self._vec_cache.pop(collection, None)

    def _load_collection(self, collection: str):
        with self._lock:
            if collection in self._vec_cache:
                return self._vec_cache[collection]
            with self.engine.connect() as conn:
                rows = conn.execute(
                    select(vectors.c.key, vectors.c.owner, vectors.c.vec, vectors.c.meta).where(vectors.c.collection == collection)
                ).all()
            keys = [r[0] for r in rows]
            owners = [r[1] for r in rows]
            mat = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1), np.float32)
            metas = [json.loads(r[3] or "{}") for r in rows]
            self._vec_cache[collection] = (keys, owners, mat, metas)
            return self._vec_cache[collection]

    def search(
        self, collection: str, query: np.ndarray, k: int = 10, owners: Optional[Iterable[str]] = None
    ) -> list[dict[str, Any]]:
        keys, own, mat, metas = self._load_collection(collection)
        if len(keys) == 0:
            return []
        q = np.asarray(query, dtype=np.float32).ravel()
        if mat.shape[1] != q.shape[0]:
            return []
        q = q / (np.linalg.norm(q) + 1e-8)
        sims = mat @ q / (np.linalg.norm(mat, axis=1) + 1e-8)
        idx = np.arange(len(keys))
        if owners is not None:
            allowed = set(owners)
            idx = np.array([i for i in idx if own[i] in allowed], dtype=int)
            if idx.size == 0:
                return []
        order = idx[np.argsort(-sims[idx])][:k]
        return [{"key": keys[i], "owner": own[i], "score": float(sims[i]), "meta": metas[i]} for i in order]

    def vectors(self, collection: str) -> dict[str, np.ndarray]:
        """Every vector of a collection by key."""
        keys, _, mat, _ = self._load_collection(collection)
        return {k: mat[i].copy() for i, k in enumerate(keys)}

    def get_vector(self, collection: str, key: str) -> Optional[np.ndarray]:
        with self.engine.connect() as conn:
            r = conn.execute(select(vectors.c.vec).where(and_(vectors.c.collection == collection, vectors.c.key == key))).first()
        return np.frombuffer(r[0], dtype=np.float32).copy() if r else None

    # Evidence images.
    def evidence_path(self, ref: str) -> Path:
        p = (self.evidence_dir / ref).resolve()
        if not str(p).startswith(str(self.evidence_dir.resolve())):
            raise ValueError("evidence reference escapes the evidence directory")
        return p

    def save_image(self, ref: str, image_bgr: np.ndarray, quality: int = 85) -> str:
        import cv2

        p = self.evidence_path(ref)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return ref

    def reset(self) -> None:
        with self._lock, self.engine.begin() as conn:
            conn.execute(delete(docs))
            conn.execute(delete(vectors))
        self._vec_cache.clear()
