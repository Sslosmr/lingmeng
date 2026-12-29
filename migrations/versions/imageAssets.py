"""C1：普通图片资源与跨节点资源绑定；保留已有 M1 数据。"""

from alembic import op
from sqlalchemy import inspect, text


revision = "c1ImageAssets"
down_revision = "b2Generation"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute('ALTER TABLE assets ALTER COLUMN "sourceJobId" DROP NOT NULL')
    # 旧资源全部是图片，新增列的默认值也用于填充这些已有记录。
    op.execute('ALTER TABLE assets ADD COLUMN "mediaType" VARCHAR(8) NOT NULL DEFAULT \'image\'')
    op.create_check_constraint("assetMediaType", "assets", '"mediaType" = \'image\'')

    # M1 的外键名称由 PostgreSQL 生成，按列找到它，避免依赖截断后的名称。
    inspector = inspect(op.get_bind())
    foreignKeyName = None
    for foreignKey in inspector.get_foreign_keys("nodeOutputs"):
        if foreignKey["constrained_columns"] == ["nodeId", "sourceJobId"]:
            foreignKeyName = foreignKey["name"]
            break
    if foreignKeyName is None:
        raise RuntimeError("未找到 M1 输出来源外键，请核对迁移基线")
    op.drop_constraint(foreignKeyName, "nodeOutputs", type_="foreignkey")

    # 资源的使用节点可以不同于原生成节点，但来源任务仍须属于同一个项目。
    op.create_foreign_key(
        "outputSourceJob", "nodeOutputs", "generationJobs",
        ["projectId", "sourceJobId"], ["projectId", "id"],
    )
    op.drop_constraint("outputShape", "nodeOutputs", type_="check")
    op.create_check_constraint(
        "outputShape", "nodeOutputs",
        '("dataType" = \'text\' AND "outputKey" = \'text\' AND "documentId" IS NOT NULL '
        'AND "assetId" IS NULL AND "sourceJobId" IS NULL) OR '
        '("dataType" = \'image\' AND "outputKey" = \'image\' AND "assetId" IS NOT NULL '
        'AND "documentId" IS NULL)',
    )


def downgrade() -> None:
    connection = op.get_bind()
    incompatible = connection.scalar(text('''
        SELECT EXISTS (SELECT 1 FROM assets WHERE "sourceJobId" IS NULL)
        OR EXISTS (SELECT 1 FROM "canvasNodes" WHERE type = 'remote-imageNode')
        OR EXISTS (
            SELECT 1 FROM "nodeOutputs" AS output
            JOIN "generationJobs" AS job ON job.id = output."sourceJobId"
            WHERE output."nodeId" <> job."nodeId"
        )
    '''))
    if incompatible:
        raise RuntimeError("已有 C1 资源或节点，不能无损降级；请使用迁移前备份恢复")

    op.drop_constraint("outputSourceJob", "nodeOutputs", type_="foreignkey")
    op.create_foreign_key(
        "nodeOutputs_nodeId_sourceJobId_fkey", "nodeOutputs", "generationJobs",
        ["nodeId", "sourceJobId"], ["nodeId", "id"],
    )
    op.drop_constraint("outputShape", "nodeOutputs", type_="check")
    op.create_check_constraint(
        "outputShape", "nodeOutputs",
        '("dataType" = \'text\' AND "outputKey" = \'text\' AND "documentId" IS NOT NULL '
        'AND "assetId" IS NULL AND "sourceJobId" IS NULL) OR '
        '("dataType" = \'image\' AND "outputKey" = \'image\' AND "assetId" IS NOT NULL '
        'AND "sourceJobId" IS NOT NULL AND "documentId" IS NULL)',
    )
    op.drop_constraint("assetMediaType", "assets", type_="check")
    op.drop_column("assets", "mediaType")
    op.execute('ALTER TABLE assets ALTER COLUMN "sourceJobId" SET NOT NULL')
