"""保存 Agent 运行模式、可选额度和项目记忆开关。"""

from alembic import op
from sqlalchemy import Boolean, Column, Integer, String, text


revision = "agentConversationControls"
down_revision = "projectMemoryFiles"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("projects", Column("agentMemoryEnabled", Boolean, nullable=False, server_default="true"))
    op.add_column("agentRuns", Column("requestedMode", String(12), nullable=False, server_default="auto"))
    op.create_check_constraint("agentRunRequestedMode", "agentRuns", "\"requestedMode\" IN ('auto', 'direct', 'planned')")
    for field in ("modelLimit", "toolLimit"):
        op.alter_column("agentRuns", field, existing_type=Integer(), nullable=True, server_default="50")


def downgrade() -> None:
    if op.get_bind().execute(text('SELECT 1 FROM "agentRuns" WHERE "modelLimit" IS NULL OR "toolLimit" IS NULL LIMIT 1')).scalar():
        raise RuntimeError("存在无上限的 Agent 运行，请使用升级前备份回退")
    for field, default in (("modelLimit", "20"), ("toolLimit", "40")):
        op.alter_column("agentRuns", field, existing_type=Integer(), nullable=False, server_default=default)
    op.drop_constraint("agentRunRequestedMode", "agentRuns", type_="check")
    op.drop_column("agentRuns", "requestedMode")
    op.drop_column("projects", "agentMemoryEnabled")
