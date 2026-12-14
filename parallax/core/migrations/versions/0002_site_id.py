"""Every row belongs to a site.

The site becomes part of the primary key of both tables, so the tables are rebuilt: the old ones
are renamed, the new ones created, every row copied with the site of the store that opens the
database (accounts get ``*``), the site written into each JSON document, and the old tables
dropped. The number of rows copied is reported back through ``config.attributes["moved"]``.

Revision ID: 0002
Revises: 0001
"""

import json

import sqlalchemy as sa
from alembic import context, op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

GLOBAL_KINDS = frozenset({"user", "session", "auth_failure", "password_reset", "reset_request"})
GLOBAL_SITE = "*"


def _rename(old: str, new: str) -> None:
    op.rename_table(old, new)
    if op.get_bind().dialect.name == "postgresql":
        # PostgreSQL keeps the primary key index name, which the new table needs.
        op.execute(sa.text(f'ALTER INDEX IF EXISTS "{old}_pkey" RENAME TO "{new}_pkey"'))


def upgrade() -> None:
    site_id = context.config.attributes["site_id"]
    bind = op.get_bind()
    _rename("docs", "docs_before_sites")
    _rename("vectors", "vectors_before_sites")
    docs = op.create_table(
        "docs",
        sa.Column("site_id", sa.String(64), primary_key=True),
        sa.Column("kind", sa.String(32), primary_key=True),
        sa.Column("id", sa.String(96), primary_key=True),
        sa.Column("camera_id", sa.String(64), nullable=True),
        sa.Column("ts", sa.Float, nullable=True),
        sa.Column("global_id", sa.String(64), nullable=True),
        sa.Column("status", sa.String(32), nullable=True),
        sa.Column("updated_at", sa.Float, nullable=False),
        sa.Column("doc", sa.Text, nullable=False),
    )
    vectors = op.create_table(
        "vectors",
        sa.Column("site_id", sa.String(64), primary_key=True),
        sa.Column("collection", sa.String(48), primary_key=True),
        sa.Column("key", sa.String(128), primary_key=True),
        sa.Column("owner", sa.String(96), nullable=True),
        sa.Column("camera_id", sa.String(64), nullable=True),
        sa.Column("ts", sa.Float, nullable=True),
        sa.Column("dim", sa.Float, nullable=False),
        sa.Column("vec", sa.LargeBinary, nullable=False),
        sa.Column("meta", sa.Text, nullable=True),
    )
    moved = 0
    rows = bind.execute(sa.text("SELECT kind, id, camera_id, ts, global_id, status, updated_at, doc FROM docs_before_sites")).all()
    out = []
    for r in rows:
        site = GLOBAL_SITE if r[0] in GLOBAL_KINDS else site_id
        try:
            body = json.loads(r[7])
            doc = json.dumps({**body, "site_id": site}, default=str) if isinstance(body, dict) else r[7]
        except ValueError:
            doc = r[7]
        out.append(dict(site_id=site, kind=r[0], id=r[1], camera_id=r[2], ts=r[3], global_id=r[4], status=r[5], updated_at=r[6], doc=doc))
    if out:
        op.bulk_insert(docs, out)
    moved += len(out)
    rows = bind.execute(sa.text("SELECT collection, key, owner, camera_id, ts, dim, vec, meta FROM vectors_before_sites")).all()
    out = [dict(site_id=site_id, collection=r[0], key=r[1], owner=r[2], camera_id=r[3], ts=r[4], dim=r[5], vec=r[6], meta=r[7]) for r in rows]
    if out:
        op.bulk_insert(vectors, out)
    moved += len(out)
    op.drop_table("vectors_before_sites")
    op.drop_table("docs_before_sites")
    op.create_index("ix_docs_site_kind_ts", "docs", ["site_id", "kind", "ts"])
    op.create_index("ix_docs_site_kind_gid", "docs", ["site_id", "kind", "global_id"])
    op.create_index("ix_docs_site_kind_cam", "docs", ["site_id", "kind", "camera_id"])
    op.create_index("ix_vectors_site_collection_owner", "vectors", ["site_id", "collection", "owner"])
    context.config.attributes["moved"] = context.config.attributes.get("moved", 0) + moved


def downgrade() -> None:
    raise NotImplementedError("rows of several sites cannot be folded back into one site")
