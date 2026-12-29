"""为子 Agent 运行记录父任务。"""

from alembic import op
from sqlalchemy import Column, text
from sqlalchemy.dialects.postgresql import UUID


revision = "agentChildSessions"
down_revision = "r4DocumentParsing"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agentRuns", Column("parentRunId", UUID))
    op.create_foreign_key("agentRunParentIdentity", "agentRuns", "agentRuns", ["parentRunId"], ["id"])
    op.create_index("agentRunParent", "agentRuns", ["parentRunId"])


def downgrade() -> None:
    if op.get_bind().execute(text('SELECT 1 FROM "agentRuns" WHERE "parentRunId" IS NOT NULL LIMIT 1')).scalar():
        raise RuntimeError("已存在子 Agent 会话，请使用升级前备份回退")
    op.drop_index("agentRunParent", table_name="agentRuns")
    op.drop_constraint("agentRunParentIdentity", "agentRuns", type_="foreignkey")
    op.drop_column("agentRuns", "parentRunId")
