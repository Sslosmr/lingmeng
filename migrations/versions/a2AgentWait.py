"""保存 Agent 等待类型与可审阅的生成输入。"""

from alembic import op
from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB


revision = "a2AgentWait"
down_revision = "a1AgentConversation"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agentRuns", Column("waitPayload", JSONB))


def downgrade() -> None:
    op.drop_column("agentRuns", "waitPayload")
