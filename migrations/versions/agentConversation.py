"""A1：持久对话、运行身份与界面消息。LangGraph 检查点由官方 saver 初始化。"""

from alembic import op
from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID


revision = "a1AgentConversation"
down_revision = "c5MusicClips"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agentConversations",
        Column("id", UUID, primary_key=True),
        Column("projectId", UUID, ForeignKey("projects.id"), nullable=False),
        Column("name", String(200), nullable=False),
        Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
        Column("updatedAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
        UniqueConstraint("projectId", "id", name="agentConversationProjectIdentity"),
        CheckConstraint("length(btrim(name)) BETWEEN 1 AND 200", name="agentConversationNameLength"),
    )
    op.create_table(
        "agentRuns",
        Column("id", UUID, primary_key=True),
        Column("conversationId", UUID, ForeignKey("agentConversations.id"), nullable=False),
        Column("requestId", UUID, nullable=False),
        Column("requestHash", String(64), nullable=False),
        Column("canvasId", UUID, ForeignKey("canvases.id"), nullable=False),
        Column("prompt", Text, nullable=False),
        Column("status", String(24), nullable=False),
        Column("modelCalls", Integer, nullable=False, server_default="0"),
        Column("toolCalls", Integer, nullable=False, server_default="0"),
        Column("modelLimit", Integer, nullable=False, server_default="20"),
        Column("toolLimit", Integer, nullable=False, server_default="40"),
        Column("waitId", String(200)),
        Column("waitQuestion", Text),
        Column("pendingResume", JSONB),
        Column("resumeHistory", JSONB, nullable=False, server_default="[]"),
        Column("error", Text),
        Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
        Column("updatedAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
        UniqueConstraint("conversationId", "requestId", name="agentRunRequestIdentity"),
        CheckConstraint("status IN ('accepted', 'running', 'waiting', 'paused', 'completed', 'cancelled')", name="agentRunStatus"),
        CheckConstraint("octet_length(prompt) BETWEEN 1 AND 32768", name="agentRunPromptLength"),
        CheckConstraint('"modelCalls" >= 0 AND "toolCalls" >= 0', name="agentRunCallCounts"),
    )
    op.create_table(
        "agentMessages",
        Column("id", UUID, primary_key=True),
        Column("conversationId", UUID, ForeignKey("agentConversations.id"), nullable=False),
        Column("runId", UUID, ForeignKey("agentRuns.id"), nullable=False),
        Column("graphMessageId", String(200), nullable=False),
        Column("position", Integer, nullable=False),
        Column("role", String(16), nullable=False),
        Column("content", Text, nullable=False),
        Column("toolName", String(80)),
        Column("toolArgs", JSONB),
        Column("toolCallId", String(200)),
        Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
        UniqueConstraint("conversationId", "graphMessageId", name="agentMessageGraphIdentity"),
        UniqueConstraint("conversationId", "position", name="agentMessagePosition"),
        CheckConstraint("role IN ('user', 'assistant', 'tool')", name="agentMessageRole"),
    )
    op.create_index("agentConversationProject", "agentConversations", ["projectId", "updatedAt"])
    op.create_index("agentRunConversation", "agentRuns", ["conversationId", "createdAt"])
    op.create_index("agentMessageConversation", "agentMessages", ["conversationId", "createdAt"])


def downgrade() -> None:
    occupied = op.get_bind().scalar(text('SELECT EXISTS (SELECT 1 FROM "agentConversations")'))
    if occupied:
        raise RuntimeError("已有 Agent 对话，不能无损降级；请使用迁移前备份恢复")
    op.drop_index("agentMessageConversation", table_name="agentMessages")
    op.drop_index("agentRunConversation", table_name="agentRuns")
    op.drop_index("agentConversationProject", table_name="agentConversations")
    op.drop_table("agentMessages")
    op.drop_table("agentRuns")
    op.drop_table("agentConversations")
