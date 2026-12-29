"""A3：保存线性计划的界面投影，执行位置仍由 LangGraph 检查点持有。"""

from alembic import op
from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB


revision = "a3AgentPlanning"
down_revision = "a2AgentWait"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agentRuns", Column("planning", JSONB))


def downgrade() -> None:
    op.drop_column("agentRuns", "planning")
