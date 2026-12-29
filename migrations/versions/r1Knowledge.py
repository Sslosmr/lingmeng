"""R1：独立文档版本、BM25 片段、已完成证据和消息引用。"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID


revision = "r1Knowledge"
down_revision = "a4ProjectMemory"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("projects", sa.Column("knowledgeRevision", sa.BigInteger, nullable=False, server_default="0"))
    op.add_column("agentMessages", sa.Column("citations", JSONB, nullable=False, server_default="[]"))
    op.create_table(
        "knowledgeDocuments",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("projectId", UUID, sa.ForeignKey("projects.id"), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("sourceType", sa.String(24), nullable=False),
        sa.Column("latestVersionId", UUID, nullable=False),
        sa.Column("activeVersionId", UUID),
        sa.Column("disabledAt", sa.DateTime(timezone=True)),
        sa.Column("createdAt", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updatedAt", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("projectId", "id", name="knowledgeDocumentProjectIdentity"),
    )
    op.create_table(
        "knowledgeVersions",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("projectId", UUID, nullable=False),
        sa.Column("documentId", UUID, nullable=False),
        sa.Column("versionNumber", sa.Integer, nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("format", sa.String(8), nullable=False),
        sa.Column("sourceIdentity", JSONB, nullable=False),
        sa.Column("storageKey", sa.String(300), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("byteSize", sa.Integer, nullable=False),
        sa.Column("content", sa.Text),
        sa.Column("blocks", JSONB),
        sa.Column("processingConfig", JSONB, nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("phase", sa.String(24), nullable=False),
        sa.Column("progress", sa.Integer, nullable=False, server_default="0"),
        sa.Column("chunkCount", sa.Integer, nullable=False, server_default="0"),
        sa.Column("error", sa.Text),
        sa.Column("createdAt", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updatedAt", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["projectId", "documentId"], ["knowledgeDocuments.projectId", "knowledgeDocuments.id"]),
        sa.UniqueConstraint("documentId", "versionNumber", name="knowledgeVersionNumber"),
        sa.UniqueConstraint("projectId", "documentId", "id", name="knowledgeVersionIdentity"),
        sa.CheckConstraint("status IN ('pending', 'running', 'ready', 'failed', 'interrupted', 'cancelled')", name="knowledgeVersionStatus"),
        sa.CheckConstraint("progress BETWEEN 0 AND 100 AND \"chunkCount\" >= 0", name="knowledgeVersionProgress"),
    )
    op.create_table(
        "knowledgeChunks",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("projectId", UUID, nullable=False),
        sa.Column("documentId", UUID, nullable=False),
        sa.Column("versionId", UUID, nullable=False),
        sa.Column("parentId", UUID),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("ordinal", sa.Integer, nullable=False),
        sa.Column("start", sa.Integer, nullable=False),
        sa.Column("end", sa.Integer, nullable=False),
        sa.Column("searchText", sa.Text, nullable=False),
        sa.Column("lexicalTokens", JSONB, nullable=False),
        sa.Column("locator", JSONB, nullable=False),
        sa.Column("contentHash", sa.String(64), nullable=False),
        sa.ForeignKeyConstraint(["projectId", "documentId", "versionId"], ["knowledgeVersions.projectId", "knowledgeVersions.documentId", "knowledgeVersions.id"]),
        sa.UniqueConstraint("versionId", "kind", "ordinal", name="knowledgeChunkOrdinal"),
        sa.CheckConstraint("kind IN ('parent', 'chunk') AND start >= 0 AND \"end\" > start", name="knowledgeChunkRange"),
    )
    op.create_index("knowledgeChunkVersion", "knowledgeChunks", ["versionId"])
    op.create_table(
        "knowledgeSearches",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("projectId", UUID, sa.ForeignKey("projects.id"), nullable=False),
        sa.Column("conversationId", UUID),
        sa.Column("runId", UUID, sa.ForeignKey("agentRuns.id")),
        sa.Column("callId", sa.String(200)),
        sa.Column("requestHash", sa.String(64), nullable=False),
        sa.Column("query", sa.Text, nullable=False),
        sa.Column("versionIds", JSONB, nullable=False),
        sa.Column("response", JSONB, nullable=False),
        sa.Column("pages", JSONB, nullable=False, server_default="{}"),
        sa.Column("readReceipts", JSONB, nullable=False, server_default="{}"),
        sa.Column("createdAt", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["projectId", "conversationId"], ["agentConversations.projectId", "agentConversations.id"]),
        sa.UniqueConstraint("runId", "callId", name="knowledgeSearchCall"),
    )


def downgrade() -> None:
    op.drop_table("knowledgeSearches")
    op.drop_table("knowledgeChunks")
    op.drop_table("knowledgeVersions")
    op.drop_table("knowledgeDocuments")
    op.drop_column("agentMessages", "citations")
    op.drop_column("projects", "knowledgeRevision")
