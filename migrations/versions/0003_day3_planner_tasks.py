"""Day 3 planner, budget, and research task fields.

Revision ID: 0003
Revises: 0002
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("runs", sa.Column("plan_json", sa.JSON(), nullable=False, server_default="{}"))
    op.add_column(
        "runs", sa.Column("resolved_entity_json", sa.JSON(), nullable=False, server_default="{}")
    )
    op.add_column(
        "runs", sa.Column("planner_repair_count", sa.Integer(), nullable=False, server_default="0")
    )
    op.add_column(
        "runs", sa.Column("tool_call_budget", sa.Integer(), nullable=False, server_default="20")
    )
    op.add_column(
        "runs", sa.Column("tool_calls_used", sa.Integer(), nullable=False, server_default="0")
    )
    op.add_column(
        "runs",
        sa.Column("supplemental_searches_used", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("tasks", sa.Column("planner_task_id", sa.String(100)))
    op.add_column("tasks", sa.Column("objective", sa.Text()))
    op.add_column("tasks", sa.Column("tool_id", sa.String(100)))
    op.add_column("tasks", sa.Column("arguments", sa.JSON(), nullable=False, server_default="{}"))
    op.add_column("tasks", sa.Column("depends_on", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("tasks", sa.Column("result", sa.JSON(), nullable=False, server_default="{}"))
    op.add_column("tasks", sa.Column("error", sa.Text()))
    op.add_column(
        "tasks",
        sa.Column("is_supplemental", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.create_index("ix_tasks_planner_task_id", "tasks", ["planner_task_id"])


def downgrade() -> None:
    op.drop_index("ix_tasks_planner_task_id", table_name="tasks")
    for column in (
        "is_supplemental",
        "error",
        "result",
        "depends_on",
        "arguments",
        "tool_id",
        "objective",
        "planner_task_id",
    ):
        op.drop_column("tasks", column)
    for column in (
        "supplemental_searches_used",
        "tool_calls_used",
        "tool_call_budget",
        "planner_repair_count",
        "resolved_entity_json",
        "plan_json",
    ):
        op.drop_column("runs", column)
