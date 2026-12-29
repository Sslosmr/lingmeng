"""R2：每文档向量进度、1024 维片段向量及检索详情。旧发布版本不回填或切换。"""

from alembic import op
from pgvector.sqlalchemy import VECTOR
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB


revision = "r2Hybrid"
down_revision = "r1Knowledge"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column("knowledgeVersions", sa.Column("embeddingConfig", JSONB))
    op.add_column("knowledgeVersions", sa.Column("embeddedChunkCount", sa.Integer, nullable=False, server_default="0"))
    op.add_column("knowledgeVersions", sa.Column("embeddingUsage", JSONB, nullable=False, server_default="{}"))
    op.create_check_constraint("knowledgeEmbeddingProgress", "knowledgeVersions", '"embeddedChunkCount" >= 0')
    op.add_column("knowledgeChunks", sa.Column("embedding", VECTOR(1024)))
    op.create_check_constraint("knowledgeChunkEmbedding", "knowledgeChunks", "embedding IS NULL OR kind = 'chunk'")
    op.add_column("knowledgeSearches", sa.Column("details", JSONB, nullable=False, server_default="{}"))


def downgrade() -> None:
    op.drop_column("knowledgeSearches", "details")
    op.drop_constraint("knowledgeChunkEmbedding", "knowledgeChunks")
    op.drop_column("knowledgeChunks", "embedding")
    op.drop_constraint("knowledgeEmbeddingProgress", "knowledgeVersions")
    op.drop_column("knowledgeVersions", "embeddingUsage")
    op.drop_column("knowledgeVersions", "embeddedChunkCount")
    op.drop_column("knowledgeVersions", "embeddingConfig")
