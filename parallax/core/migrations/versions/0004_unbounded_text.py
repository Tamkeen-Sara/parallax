"""Text columns without a length limit.

The first schemas gave the indexed text columns lengths (for example ``status`` 32 characters).
SQLite never enforces them, so real data grew past them: a review keeps its item id in ``status``.
PostgreSQL does enforce them, so on PostgreSQL every such column becomes ``VARCHAR`` without a
length. Nothing changes on SQLite.

Revision ID: 0004
Revises: 0003
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

COLUMNS = {
    "docs": ("site_id", "kind", "id", "camera_id", "global_id", "status"),
    "vectors": ("site_id", "collection", "key", "owner", "camera_id"),
}


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for table, cols in COLUMNS.items():
        for col in cols:
            op.alter_column(table, col, type_=sa.String())


def downgrade() -> None:
    pass
