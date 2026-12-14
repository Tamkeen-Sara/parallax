"""Vector search with pgvector on PostgreSQL.

On PostgreSQL the ``vectors`` table gains an ``embedding`` column of the pgvector type, filled
from the stored float32 bytes, and ``Store.search`` ranks by cosine distance in the database. The
column has no fixed dimension because collections differ in size, so the search is exact, which
is fast enough for one campus; an approximate index per collection can be added when needed. On
SQLite nothing changes: vectors are searched with NumPy.

Revision ID: 0003
Revises: 0002
"""

import numpy as np
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def _literal(blob: bytes) -> str:
    return "[" + ",".join(f"{x:.9g}" for x in np.frombuffer(blob, dtype=np.float32)) + "]"


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    op.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))
    op.execute(sa.text("ALTER TABLE vectors ADD COLUMN embedding vector"))
    rows = bind.execute(sa.text("SELECT site_id, collection, key, vec FROM vectors")).all()
    for r in rows:
        bind.execute(sa.text("UPDATE vectors SET embedding = CAST(:e AS vector) WHERE site_id = :s AND collection = :c AND key = :k"),
                     {"e": _literal(r[3]), "s": r[0], "c": r[1], "k": r[2]})


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(sa.text("ALTER TABLE vectors DROP COLUMN embedding"))
