"""The first store schema: JSON documents by kind and vectors by collection, without sites.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "docs",
        sa.Column("kind", sa.String(32), primary_key=True),
        sa.Column("id", sa.String(96), primary_key=True),
        sa.Column("camera_id", sa.String(64), nullable=True),
        sa.Column("ts", sa.Float, nullable=True),
        sa.Column("global_id", sa.String(64), nullable=True),
        sa.Column("status", sa.String(32), nullable=True),
        sa.Column("updated_at", sa.Float, nullable=False),
        sa.Column("doc", sa.Text, nullable=False),
    )
    op.create_index("ix_docs_kind_ts", "docs", ["kind", "ts"])
    op.create_index("ix_docs_kind_gid", "docs", ["kind", "global_id"])
    op.create_index("ix_docs_kind_cam", "docs", ["kind", "camera_id"])
    op.create_table(
        "vectors",
        sa.Column("collection", sa.String(48), primary_key=True),
        sa.Column("key", sa.String(128), primary_key=True),
        sa.Column("owner", sa.String(96), nullable=True),
        sa.Column("camera_id", sa.String(64), nullable=True),
        sa.Column("ts", sa.Float, nullable=True),
        sa.Column("dim", sa.Float, nullable=False),
        sa.Column("vec", sa.LargeBinary, nullable=False),
        sa.Column("meta", sa.Text, nullable=True),
    )
    op.create_index("ix_vectors_collection_owner", "vectors", ["collection", "owner"])


def downgrade() -> None:
    op.drop_table("vectors")
    op.drop_table("docs")
