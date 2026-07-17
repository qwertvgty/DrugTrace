"""Day 2 gateway provenance fields.

Revision ID: 0002
Revises: 0001
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "tool_calls",
        sa.Column("tooluniverse_version", sa.String(32), nullable=False, server_default="1.3.1"),
    )
    op.add_column(
        "tool_calls", sa.Column("replayed", sa.Boolean(), nullable=False, server_default=sa.false())
    )
    op.add_column("tool_calls", sa.Column("replay_snapshot_at", sa.DateTime(timezone=True)))


def downgrade() -> None:
    op.drop_column("tool_calls", "replay_snapshot_at")
    op.drop_column("tool_calls", "replayed")
    op.drop_column("tool_calls", "tooluniverse_version")
