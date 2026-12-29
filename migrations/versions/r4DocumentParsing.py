"""R4：保存解析覆盖范围、告警和范围确认。"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB


revision = "r4DocumentParsing"
down_revision = "r2Hybrid"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("knowledgeVersions", sa.Column("parseReport", JSONB, nullable=False, server_default="{}"))
    op.drop_constraint("knowledgeVersionStatus", "knowledgeVersions")
    op.create_check_constraint("knowledgeVersionStatus", "knowledgeVersions",
                               "status IN ('pending', 'running', 'needsReview', 'ready', 'failed', 'interrupted', 'cancelled')")


def downgrade() -> None:
    if op.get_bind().execute(sa.text("""SELECT 1 FROM "knowledgeVersions" WHERE format IN ('pdf', 'docx') LIMIT 1""")).scalar():
        raise RuntimeError("已存在 R4 文档版本，请使用升级前备份回退")
    op.drop_constraint("knowledgeVersionStatus", "knowledgeVersions")
    op.create_check_constraint("knowledgeVersionStatus", "knowledgeVersions",
                               "status IN ('pending', 'running', 'ready', 'failed', 'interrupted', 'cancelled')")
    op.drop_column("knowledgeVersions", "parseReport")
