"""C2：参考图准备独立于收费提交，旧快照和任务继续保留。"""

from alembic import op
from sqlalchemy import Column, text
from sqlalchemy.dialects.postgresql import JSONB


revision = "c2ReferenceImages"
down_revision = "c1ImageAssets"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("generationJobs", Column("preparedReferences", JSONB, nullable=False, server_default="[]"))
    op.create_check_constraint("jobPreparedReferences", "generationJobs", 'jsonb_typeof("preparedReferences") = \'array\'')
    op.drop_constraint("jobAction", "generationJobs", type_="check")
    op.create_check_constraint(
        "jobAction", "generationJobs",
        '"nextAction" IS NULL OR "nextAction" IN (\'prepare\',\'submit\',\'query\',\'persist\',\'cancel\',\'verify\')',
    )


def downgrade() -> None:
    incompatible = op.get_bind().scalar(text('''
        SELECT EXISTS (SELECT 1 FROM "generationJobs" WHERE "inputSnapshot"->>'snapshotVersion' = '2')
    '''))
    if incompatible:
        raise RuntimeError("已有 C2 输入快照，不能无损降级；请使用迁移前备份恢复")
    op.drop_constraint("jobAction", "generationJobs", type_="check")
    op.create_check_constraint(
        "jobAction", "generationJobs",
        '"nextAction" IS NULL OR "nextAction" IN (\'submit\',\'query\',\'persist\',\'cancel\',\'verify\')',
    )
    op.drop_constraint("jobPreparedReferences", "generationJobs", type_="check")
    op.drop_column("generationJobs", "preparedReferences")
