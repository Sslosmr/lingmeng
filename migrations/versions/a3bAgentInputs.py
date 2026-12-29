"""A3b：不可变文本附件和用户消息输入快照。"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID


revision = "a3bAgentInputs"
down_revision = "a3AgentPlanning"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agentMessages", sa.Column("inputSnapshot", JSONB))
    op.drop_constraint("agentRunPromptLength", "agentRuns", type_="check")
    op.create_check_constraint("agentRunPromptLength", "agentRuns", "octet_length(prompt) <= 32768")
    op.create_table(
        "agentAttachments",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("projectId", UUID, sa.ForeignKey("projects.id"), nullable=False),
        sa.Column("requestId", UUID, nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("format", sa.String(8), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("byteSize", sa.Integer, nullable=False),
        sa.Column("createdAt", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("projectId", "requestId", name="agentAttachmentRequestIdentity"),
        sa.CheckConstraint("format IN ('txt', 'md')", name="agentAttachmentFormat"),
        sa.CheckConstraint('octet_length(content) <= 1048576 AND "byteSize" <= 1048576', name="agentAttachmentSize"),
    )


def downgrade() -> None:
    emptyPrompts = op.get_bind().scalar(sa.text("SELECT count(*) FROM \"agentRuns\" WHERE octet_length(prompt) = 0"))
    if emptyPrompts:
        raise RuntimeError("已有纯附件消息，不能无损降级到要求非空 prompt 的旧协议")
    op.drop_table("agentAttachments")
    op.drop_column("agentMessages", "inputSnapshot")
    op.drop_constraint("agentRunPromptLength", "agentRuns", type_="check")
    op.create_check_constraint("agentRunPromptLength", "agentRuns", "octet_length(prompt) BETWEEN 1 AND 32768")
